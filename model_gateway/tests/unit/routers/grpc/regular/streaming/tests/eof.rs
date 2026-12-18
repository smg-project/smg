//! Test gateway parsers and SSE events with exact gRPC frames.

use std::{pin::Pin, sync::atomic::Ordering, task::Poll, time::Duration};

use axum::http::{HeaderMap, HeaderValue, StatusCode};
use bytes::BufMut;
use futures::{stream, Stream, StreamExt as _};
use http_body::Frame;
use http_body_util::StreamBody;
use openai_protocol::{
    chat::ChatCompletionRequest, profile::ProviderProfile, worker::HealthCheckConfig,
};
use prost::Message as ProstMessage;
use smg_grpc_client::{
    codec::SizedProstCodec,
    vllm_engine::{
        proto, proto::generate_response::Response as GenerationEvent, AbortOnDropStream,
        VllmEngineClient,
    },
};
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::Worker,
};
use tokio::{sync::oneshot, task::JoinHandle, time::timeout};
use tonic::codec::Codec;

pub(super) use super::super::character_tokenizer::CharacterTokenizer;
use super::super::*;
use crate::routers::{
    common::sse::SseReceiver,
    grpc::{
        backend_client::BasicWorkerBuilder,
        regular::{
            processor::ResponseProcessor,
            symphony::{Asks, Assignment},
        },
        test_engine::mock_engine,
        testing::output_assignment,
    },
};

/// A current-thread runtime for a test that drives its stream by hand: the
/// metrics recorder is thread-local, so what the stream records is read on
/// the thread that ran it.
pub(super) fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a current-thread runtime")
}

/// The next pull on `body`, polled once.
pub(super) async fn pull(body: &mut DrivenBody) -> Poll<Option<Result<Bytes, std::io::Error>>> {
    std::future::poll_fn(|cx| Poll::Ready(Pin::new(&mut *body).poll_next(cx))).await
}

pub(crate) fn chunk(index: u32, text: &str) -> proto::GenerateResponse {
    chunk_of_ids(index, text.chars().map(u32::from).collect())
}

/// A chunk of raw token ids: an id that is no character (a surrogate) is one
/// the character tokenizer cannot decode.
pub(crate) fn chunk_of_ids(index: u32, token_ids: Vec<u32>) -> proto::GenerateResponse {
    proto::GenerateResponse {
        response: Some(GenerationEvent::Chunk(proto::GenerateStreamChunk {
            index,
            completion_tokens: token_ids.len() as u32,
            token_ids,
            ..Default::default()
        })),
    }
}

/// A chunk that also reports one logprob per token.
pub(super) fn chunk_with_logprobs(index: u32, text: &str) -> proto::GenerateResponse {
    let mut response = chunk(index, text);
    if let Some(GenerationEvent::Chunk(chunk)) = &mut response.response {
        chunk.output_logprobs = Some(proto::OutputLogProbs {
            token_logprobs: vec![-0.5; chunk.token_ids.len()],
            token_ids: chunk.token_ids.clone(),
            top_logprobs: Vec::new(),
        });
    }
    response
}

pub(crate) fn complete(index: u32, reason: &str) -> proto::GenerateResponse {
    complete_with_prompt(index, reason, 1)
}

pub(super) fn complete_with_prompt(
    index: u32,
    reason: &str,
    prompt_tokens: u32,
) -> proto::GenerateResponse {
    proto::GenerateResponse {
        response: Some(GenerationEvent::Complete(proto::GenerateComplete {
            index,
            finish_reason: reason.to_string(),
            prompt_tokens,
            completion_tokens: 12,
            ..Default::default()
        })),
    }
}

/// The mock server accepts the client connection. This test supplies the
/// response frames and controls EOF.
pub(crate) async fn scripted_stream(
    responses: Vec<proto::GenerateResponse>,
    grpc_status: &'static str,
) -> (ProtoStream, JoinHandle<()>) {
    let frames: Vec<Result<Frame<Bytes>, tonic::Status>> = responses
        .iter()
        .map(|response| Ok(data_frame(response)))
        .chain(std::iter::once(Ok(trailers_frame(grpc_status))))
        .collect();
    let (client, server) = mock_client().await;
    let stream = response_stream(stream::iter(frames), client);
    (stream, server)
}

/// A stream the worker ends with `status`, its metadata in the trailers, before any response.
pub(crate) async fn status_stream(status: &tonic::Status) -> (ProtoStream, JoinHandle<()>) {
    let mut trailers = status.metadata().clone().into_headers();
    trailers.insert("grpc-status", HeaderValue::from(status.code() as i32));
    let message = HeaderValue::from_str(status.message()).expect("a header-safe message");
    trailers.insert("grpc-message", message);
    let (client, server) = mock_client().await;
    let frames = stream::iter([Ok(Frame::trailers(trailers))]);
    (response_stream(frames, client), server)
}

/// [`scripted_stream`] with the frames after `first` held back until `gate`
/// fires: the processor sees the first engine output on its own.
pub(crate) async fn gated_stream(
    first: Vec<proto::GenerateResponse>,
    gate: oneshot::Receiver<()>,
    rest: Vec<proto::GenerateResponse>,
    grpc_status: &'static str,
) -> (ProtoStream, JoinHandle<()>) {
    staged_stream(vec![(None, first), (Some(gate), rest)], grpc_status).await
}

/// The gRPC frames of one stage of a [`staged_stream`].
type StageFrames = Vec<Result<Frame<Bytes>, tonic::Status>>;

/// A stream whose frames come in stages, each stage's frames once its gate
/// has opened (`None`: at once), the end with `grpc_status` after the last.
pub(crate) async fn staged_stream(
    stages: Vec<(Option<oneshot::Receiver<()>>, Vec<proto::GenerateResponse>)>,
    grpc_status: &'static str,
) -> (ProtoStream, JoinHandle<()>) {
    let stages: Vec<(Option<oneshot::Receiver<()>>, StageFrames)> = stages
        .into_iter()
        .map(|(gate, responses)| {
            let frames = responses
                .iter()
                .map(|response| Ok(data_frame(response)))
                .collect();
            (gate, frames)
        })
        .collect();
    let (client, server) = mock_client().await;
    let body = stream::iter(stages)
        .then(|(gate, frames)| async move {
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            stream::iter(frames)
        })
        .flatten()
        .chain(stream::iter([Ok(trailers_frame(grpc_status))]));
    (response_stream(body, client), server)
}

/// One length-prefixed gRPC data frame carrying `response`.
pub(super) fn data_frame<M: ProstMessage>(response: &M) -> Frame<Bytes> {
    let encoded = response.encode_to_vec();
    let mut frame = Vec::with_capacity(encoded.len() + 5);
    frame.put_u8(0);
    frame.put_u32(encoded.len() as u32);
    frame.extend_from_slice(&encoded);
    Frame::data(Bytes::from(frame))
}

/// The trailers frame that ends a gRPC response with `grpc_status`.
pub(super) fn trailers_frame(grpc_status: &'static str) -> Frame<Bytes> {
    let mut trailers = HeaderMap::new();
    trailers.insert("grpc-status", HeaderValue::from_static(grpc_status));
    Frame::trailers(trailers)
}

/// A decoded gRPC response stream of `M` frames over `body`.
pub(super) fn decoded_stream<M, S>(body: S) -> tonic::Streaming<M>
where
    M: ProstMessage + Default + Send + 'static,
    S: Stream<Item = Result<Frame<Bytes>, tonic::Status>> + Send + 'static,
{
    let mut codec = SizedProstCodec::<M, M>::default();
    tonic::Streaming::new_response(
        codec.decoder(),
        StreamBody::new(body),
        StatusCode::OK,
        None,
        None,
    )
}

/// A decoded response stream over `body`, owned by `client` as a worker
/// stream that was never dispatched (nothing to cancel on drop).
fn response_stream<S>(body: S, client: VllmEngineClient) -> ProtoStream
where
    S: Stream<Item = Result<Frame<Bytes>, tonic::Status>> + Send + 'static,
{
    let stream = AbortOnDropStream::new(decoded_stream(body), "eof-test".to_string(), client);
    // No generation was sent to the mock, so there is nothing to cancel.
    stream.mark_completed();
    ProtoStream::Vllm(stream)
}

/// The mock worker a test's client connects to, as its URL and its server
/// task. The test supplies the response frames itself; the server only
/// accepts the connection.
pub(super) async fn mock_worker_endpoint() -> (String, JoinHandle<()>) {
    mock_engine("eof-test").await
}

async fn mock_client() -> (VllmEngineClient, JoinHandle<()>) {
    let (url, server) = mock_worker_endpoint().await;
    let client = VllmEngineClient::connect(&url)
        .await
        .expect("connect mock worker");
    (client, server)
}

pub(super) fn processor() -> StreamingProcessor {
    StreamingProcessor::new("vllm")
}

fn chat_with_format(
    request: &ChatCompletionRequest,
    tool: Option<&str>,
    reasoning: Option<&str>,
    prompt: &str,
    forced: bool,
) -> ChatResponseSpec {
    let assignment = output_assignment(Asks::Chat(request), tool, reasoning, prompt, forced);
    ChatResponseSpec::for_request(
        request,
        ProviderProfile::for_model(&request.model),
        assignment,
    )
}

fn messages_with_format(
    request: &messages::CreateMessageRequest,
    tool: Option<&str>,
    reasoning: Option<&str>,
    prompt: &str,
) -> MessagesResponseSpec {
    let mut spec = MessagesResponseSpec::from(request);
    spec.symphony = output_assignment(
        Asks::for_messages(request, false),
        tool,
        reasoning,
        prompt,
        false,
    );
    spec
}

pub(super) fn dispatch() -> context::DispatchMetadata {
    context::DispatchMetadata {
        request_id: "chatcmpl-eof".to_string(),
        model: "eof-test".to_string(),
        created: 1,
        weight_version: None,
        selection: None,
    }
}

fn byte_fallback_tokenizer() -> Arc<dyn Tokenizer> {
    let definition = serde_json::json!({
        "version":"1.0", "added_tokens":[],
        "model":{"type":"WordLevel", "unk_token":"[UNK]", "vocab":{
            "[UNK]":0, "<0x74>":1, "<0xF2>":2, " suffix":3, "<0xA9>":4
        }},
        "decoder":{"type":"Sequence", "decoders":[
            {"type":"ByteFallback"}, {"type":"Fuse"}
        ]}
    });
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), serde_json::to_vec(&definition).unwrap()).unwrap();
    Arc::new(llm_tokenizer::HuggingFaceTokenizer::from_file(file.path().to_str().unwrap()).unwrap())
}

#[tokio::test]
async fn byte_fallback_completion_sse_keeps_tail_and_exact_usage() {
    let tokenizer = byte_fallback_tokenizer();
    // `t` streams at once. A <0xF2> after it that the end cuts is the start
    // of a character the model never finished: nothing stands for it. A
    // <0xA9> after it is a stray byte: the end releases its replacement
    // character (batch decoding would rewrite `t` too, which the stream never
    // does), and a stop on that character hides it. A run a later token
    // closes renders as batch decoding does.
    for (ids, stop, expected) in [
        (vec![1, 2, 3], None, "t\u{FFFD} suffix"),
        (vec![1, 2], None, "t"),
        (vec![1, 4], None, "t\u{FFFD}"),
        (vec![1, 1], None, "tt"),
        (vec![1, 4], Some("�"), "t"),
    ] {
        let mut frames: Vec<_> = ids
            .iter()
            .map(|id| proto::GenerateResponse {
                response: Some(GenerationEvent::Chunk(proto::GenerateStreamChunk {
                    token_ids: vec![*id],
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    ..Default::default()
                })),
            })
            .collect();
        let mut terminal = complete(0, "length");
        if let Some(GenerationEvent::Complete(complete)) = &mut terminal.response {
            complete.completion_tokens = ids.len() as u32;
        }
        frames.push(terminal);
        let (stream, server) = scripted_stream(frames, "0").await;
        let request: openai_protocol::completion::CompletionRequest = serde_json::from_value(
            serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true,
                "ignore_eos":true, "max_tokens":ids.len(), "stop":stop,
                "stream_options":{"include_usage":true}}),
        )
        .unwrap();
        let response = Arc::new(processor())
            .process_completion_streaming_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                CompletionResponseSpec::new(&request, Vec::new()),
                dispatch(),
                tokenizer.clone(),
                None,
                None,
                utils::StreamSource::new(None, &dispatch(), metrics_labels::ENDPOINT_COMPLETIONS),
            )
            .await;
        let body = timeout(
            Duration::from_secs(5),
            axum::body::to_bytes(response.into_body(), 65536),
        )
        .await
        .unwrap()
        .unwrap();
        server.abort();
        let wire = String::from_utf8(body.to_vec()).unwrap();
        assert_eq!(wire.matches("data: [DONE]").count(), 1, "{wire}");
        let events: Vec<Value> = wire
            .lines()
            .filter_map(|line| {
                line.strip_prefix("data: ")
                    .filter(|json| *json != "[DONE]")
                    .map(|json| serde_json::from_str(json).unwrap())
            })
            .collect();
        assert!(
            !events.iter().any(|event| event.get("error").is_some()),
            "{wire}"
        );
        let text: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, expected, "{ids:?} {stop:?}");
        assert!(
            events
                .iter()
                .any(|event| event["choices"][0]["finish_reason"]
                    == if stop.is_some() { "stop" } else { "length" }),
            "{wire}"
        );
        let usages: Vec<_> = events
            .iter()
            .filter(|event| event["usage"].is_object())
            .collect();
        assert_eq!(usages.len(), 1, "{wire}");
        assert_eq!(usages[0]["usage"]["completion_tokens"], ids.len());
        assert_eq!(usages[0]["usage"]["prompt_tokens"], 1);
    }
}

/// The SSE events of a streamed completion of `request` over `frames`, read
/// to the end of the body.
async fn completion_events(
    frames: Vec<proto::GenerateResponse>,
    request: Value,
) -> (String, Vec<Value>) {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let (stream, server) = scripted_stream(frames, "0").await;
    let request: openai_protocol::completion::CompletionRequest =
        serde_json::from_value(request).unwrap();
    let response = Arc::new(processor())
        .process_completion_streaming_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            CompletionResponseSpec::new(&request, Vec::new()),
            dispatch(),
            tokenizer,
            None,
            None,
            utils::StreamSource::new(None, &dispatch(), metrics_labels::ENDPOINT_COMPLETIONS),
        )
        .await;
    let body = timeout(
        Duration::from_secs(5),
        axum::body::to_bytes(response.into_body(), 65536),
    )
    .await
    .unwrap()
    .unwrap();
    server.abort();
    let wire = String::from_utf8(body.to_vec()).unwrap();
    let events = wire
        .lines()
        .filter_map(|line| {
            line.strip_prefix("data: ")
                .filter(|json| *json != "[DONE]")
                .map(|json| serde_json::from_str(json).unwrap())
        })
        .collect();
    (wire, events)
}

/// Eight choices whose chunks come in the order 7, 2, 5, 0, 3, 6, 1, 4, each
/// holding a character the stop `zz` may begin, and an engine that ends
/// without a Complete: the held text goes out at the end in choice order, not
/// in the order the chunks came in. Eight choices, so that a map's iteration
/// order matches the choice order by chance in one run of forty thousand,
/// not one in six.
#[tokio::test]
async fn completion_open_choices_finish_in_choice_order_at_eof() {
    let (wire, events) = completion_events(
        vec![
            chunk(7, "hz"),
            chunk(2, "cz"),
            chunk(5, "fz"),
            chunk(0, "az"),
            chunk(3, "dz"),
            chunk(6, "gz"),
            chunk(1, "bz"),
            chunk(4, "ez"),
        ],
        serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true, "n":8,
            "max_tokens":4, "stop":"zz"}),
    )
    .await;
    assert!(
        !events.iter().any(|event| event.get("error").is_some()),
        "{wire}"
    );
    let texts: Vec<(u64, &str)> = events
        .iter()
        .filter_map(|event| {
            let choice = &event["choices"][0];
            Some((choice["index"].as_u64()?, choice["text"].as_str()?))
        })
        .collect();
    assert_eq!(
        texts,
        [
            (7, "h"),
            (2, "c"),
            (5, "f"),
            (0, "a"),
            (3, "d"),
            (6, "g"),
            (1, "b"),
            (4, "e"),
            (0, "z"),
            (1, "z"),
            (2, "z"),
            (3, "z"),
            (4, "z"),
            (5, "z"),
            (6, "z"),
            (7, "z"),
        ],
        "the streamed characters as they came, then the held ones in choice order: {wire}"
    );
}

/// A chunk for a choice index at or past the request's `n` is a decoding
/// failure, as it is on the chat stream, not a choice the stream grows.
#[tokio::test]
async fn completion_chunk_for_a_choice_past_n_is_a_decoding_failure() {
    let (wire, events) = completion_events(
        vec![chunk(0, "a"), chunk(1, "b"), complete(0, "length")],
        serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true, "max_tokens":4}),
    )
    .await;
    assert!(
        events.iter().any(|event| event.get("error").is_some()),
        "{wire}"
    );
    assert!(
        wire.contains("engine sent choice index 1; the request expects 1 choice(s)"),
        "{wire}"
    );
}

#[tokio::test]
async fn byte_fallback_generate_mid_run_stop_reports_gateway_stop() {
    // `t` `t` then <0xF2>: the string stop `tt` closes at the second token,
    // mid-run, not in the end-of-input tail; the response reports it.
    let tokenizer = byte_fallback_tokenizer();
    let mut terminal = complete(0, "length");
    if let Some(GenerationEvent::Complete(complete)) = &mut terminal.response {
        complete.output_ids = vec![1, 1, 2];
        complete.completion_tokens = 3;
    }
    let (stream, server) = scripted_stream(vec![terminal], "0").await;
    let mut decoder = StopSequenceDecoder::new(
        tokenizer,
        llm_tokenizer::StopSequenceConfig::default().with_stop_sequence("tt"),
        true,
    );
    let processor = ResponseProcessor::new();
    let responses = processor
        .process_non_streaming_generate_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            dispatch(),
            &mut decoder,
            None,
            Instant::now(),
            metrics_labels::ENDPOINT_GENERATE,
        )
        .await
        .unwrap();
    server.abort();
    let wire = serde_json::to_value(&responses[0]).unwrap();
    assert_eq!(wire["text"], "");
    assert_eq!(wire["meta_info"]["finish_reason"]["type"], "stop");
    assert_eq!(wire["meta_info"]["matched_stop"], "tt");
}

#[tokio::test]
async fn byte_fallback_generate_stop_token_keeps_the_engine_matched_stop() {
    // The engine finishes on a stop token (EOS or a request stop_token_ids
    // entry): the local decoder stops on it too, without a string match, and
    // the response keeps the engine's matched stop, the token id.
    let tokenizer = byte_fallback_tokenizer();
    let mut terminal = complete(0, "stop");
    if let Some(GenerationEvent::Complete(complete)) = &mut terminal.response {
        complete.output_ids = vec![1, 1, 3];
        complete.completion_tokens = 3;
        complete.matched_stop = Some(proto::generate_complete::MatchedStop::MatchedTokenId(3));
    }
    let (stream, server) = scripted_stream(vec![terminal], "0").await;
    let mut decoder = StopSequenceDecoder::new(
        tokenizer,
        llm_tokenizer::StopSequenceConfig::default().with_stop_token(3),
        true,
    );
    let processor = ResponseProcessor::new();
    let responses = processor
        .process_non_streaming_generate_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            dispatch(),
            &mut decoder,
            None,
            Instant::now(),
            metrics_labels::ENDPOINT_GENERATE,
        )
        .await
        .unwrap();
    server.abort();
    let wire = serde_json::to_value(&responses[0]).unwrap();
    assert_eq!(wire["text"], "tt");
    assert_eq!(wire["meta_info"]["finish_reason"]["type"], "stop");
    assert_eq!(wire["meta_info"]["matched_stop"], 3);
}

#[tokio::test]
async fn byte_fallback_generate_eof_reports_gateway_stop() {
    let tokenizer = byte_fallback_tokenizer();
    // `t`, then a stray <0xA9> the end releases as a replacement character:
    // the stop on that character is the gateway's, found in the tail.
    let mut terminal = complete(0, "length");
    if let Some(GenerationEvent::Complete(complete)) = &mut terminal.response {
        complete.output_ids = vec![1, 4];
        complete.completion_tokens = 2;
    }
    let (stream, server) = scripted_stream(vec![terminal], "0").await;
    let mut decoder = StopSequenceDecoder::new(
        tokenizer,
        llm_tokenizer::StopSequenceConfig::default().with_stop_sequence("�"),
        true,
    );
    let processor = ResponseProcessor::new();
    let responses = processor
        .process_non_streaming_generate_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            dispatch(),
            &mut decoder,
            None,
            Instant::now(),
            metrics_labels::ENDPOINT_GENERATE,
        )
        .await
        .unwrap();
    server.abort();
    let wire = serde_json::to_value(&responses[0]).unwrap();
    assert_eq!(wire["text"], "t");
    assert_eq!(wire["meta_info"]["finish_reason"]["type"], "stop");
    assert_eq!(wire["meta_info"]["matched_stop"], "�");
}

#[tokio::test]
async fn generate_choices_each_carry_the_whole_prompt_beside_partial_prompt_logprobs() {
    // Two choices of a four-token prompt whose logprobs start at its third
    // token: each answer carries the whole prompt beside the two logprob
    // positions.
    let terminal = |index| {
        let mut terminal = complete_with_prompt(index, "stop", 4);
        if let Some(GenerationEvent::Complete(complete)) = &mut terminal.response {
            complete.input_logprobs = Some(proto::InputLogProbs {
                token_logprobs: vec![
                    proto::InputTokenLogProb { value: None },
                    proto::InputTokenLogProb { value: Some(-0.5) },
                ],
                token_ids: vec![12, 13],
                top_logprobs: Vec::new(),
            });
        }
        terminal
    };
    let (stream, server) = scripted_stream(vec![terminal(0), terminal(1)], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
    // The spec as request building leaves it: the request's own settings
    // and the resolved prompt.
    let request: openai_protocol::generate::GenerateRequest = serde_json::from_value(json!({
        "input_ids": [10, 11, 12, 13],
        "return_logprob": true,
        "logprob_start_len": 2,
        "return_prompt_token_ids": true,
        "sampling_params": {"n": 2},
    }))
    .expect("generate request");
    let mut spec = GenerateResponseSpec::from(&request);
    let ids: Arc<[u32]> = Arc::from([10, 11, 12, 13]);
    spec.input_ids = Some(Arc::clone(&ids));
    let responses = ResponseProcessor::new()
        .process_non_streaming_generate_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            dispatch(),
            &mut decoder,
            Some(&spec),
            Instant::now(),
            metrics_labels::ENDPOINT_GENERATE,
        )
        .await
        .unwrap();
    server.abort();
    assert_eq!(responses.len(), 2, "one answer per choice");
    for response in &responses {
        let echoed = response.prompt_token_ids.as_ref().expect("the echo");
        assert!(Arc::ptr_eq(echoed, &ids), "the spec's list, not a copy");
        let wire = serde_json::to_value(response).unwrap();
        assert_eq!(wire["prompt_token_ids"], json!([10, 11, 12, 13]));
        assert_eq!(
            wire["meta_info"]["input_token_logprobs"],
            json!([[null, 12.0], [-0.5, 13.0]])
        );
    }
}

pub(super) fn chat_spec(with_tools: bool) -> ChatResponseSpec {
    chat_spec_with(with_tools, None, if with_tools { "json" } else { "qwen3" })
}

/// [`chat_spec`] with a `tool_choice` (`"required"`, a named function, ...).
fn chat_spec_with(with_tools: bool, tool_choice: Option<Value>, format: &str) -> ChatResponseSpec {
    let mut request = serde_json::json!({
        "model": "eof-test", "messages": [], "stream": true,
        "separate_reasoning": true, "n": 2
    });
    if with_tools {
        request["tools"] = serde_json::json!([{
            "type": "function", "function": {
                "name": "lookup", "parameters": {"type": "object", "properties": {}}
            }
        }]);
    }
    if let Some(tool_choice) = tool_choice {
        request["tool_choice"] = tool_choice;
    }
    let request = serde_json::from_value::<ChatCompletionRequest>(request).expect("chat request");
    let forced = request
        .tool_choice
        .as_ref()
        .is_some_and(|choice| choice.forces_call());
    chat_with_format(&request, Some(format), None, "", forced)
}

pub(super) async fn collect_events(mut rx: SseReceiver) -> Vec<Value> {
    let mut events = Vec::new();
    while let Some(frame) = rx.recv().await {
        let frame = frame.expect("successful SSE write");
        let text = std::str::from_utf8(&frame).expect("UTF-8 SSE");
        for line in text.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                events.push(serde_json::from_str(data).expect("SSE JSON"));
            }
        }
    }
    events
}

/// A Messages answer to `frames` over a scripted stream, under `spec` and
/// its assigned format: the SSE events of the streaming path, or the content blocks
/// of the unary one, as JSON values. The streaming path's events are
/// collected beside the processor (the SSE channel is bounded).
async fn messages_answer(
    frames: Vec<proto::GenerateResponse>,
    spec: MessagesResponseSpec,
    metadata: context::DispatchMetadata,
    tokenizer: Arc<dyn Tokenizer>,
    streaming: bool,
) -> Vec<Value> {
    let (stream, server) = scripted_stream(frames, "0").await;
    let answer = if streaming {
        let (tx, rx) = sse_channel();
        #[expect(
            clippy::disallowed_methods,
            reason = "fixture collector is joined before assertions"
        )]
        let collector = tokio::spawn(collect_events(rx));
        let result = StreamingProcessor::new("vllm")
            .process_messages_streaming_chunks(
                stream,
                metadata,
                tokenizer,
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collector.await.unwrap();
        assert!(result.is_ok(), "{result:?}");
        events
    } else {
        let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
        let (response, _) = ResponseProcessor::new()
            .process_non_streaming_messages_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                spec,
                metadata,
                &mut decoder,
            )
            .await
            .unwrap_or_else(|error| panic!("{}", error.status()));
        let response = serde_json::to_value(response).unwrap();
        response["content"].as_array().unwrap().clone()
    };
    server.abort();
    answer
}

/// The thinking and the text of a Messages answer, each joined from its
/// pieces: the deltas of a stream's events, the blocks of a unary answer.
fn thinking_and_text(answer: &[Value], streaming: bool) -> (String, String) {
    let joined = |field: &str| -> String {
        answer
            .iter()
            .map(|item| if streaming { &item["delta"] } else { item })
            .filter_map(|piece| piece[field].as_str())
            .collect()
    };
    (joined("thinking"), joined("text"))
}

async fn chat_events(
    responses: Vec<proto::GenerateResponse>,
    with_tools: bool,
    grpc_status: &'static str,
) -> (Result<(), utils::StreamFailure>, Vec<Value>) {
    chat_events_with_spec(responses, chat_spec(with_tools), grpc_status).await
}

async fn chat_events_with_spec(
    responses: Vec<proto::GenerateResponse>,
    spec: ChatResponseSpec,
    grpc_status: &'static str,
) -> (Result<(), utils::StreamFailure>, Vec<Value>) {
    let (stream, server) = scripted_stream(responses, grpc_status).await;
    let (tx, rx) = sse_channel();
    let result = processor()
        .process_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            (spec.stop.clone(), None, false, false, false),
            spec,
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    (result, events)
}

pub(super) fn chat_text(events: &[Value], index: u32, field: &str) -> String {
    events
        .iter()
        .filter_map(|event| {
            let choice = &event["choices"][0];
            if choice["index"] == index {
                choice["delta"][field].as_str()
            } else {
                None
            }
        })
        .collect()
}

fn byte_fallback_eof_frames(ids: &[u32]) -> Vec<proto::GenerateResponse> {
    let chunk = proto::GenerateResponse {
        response: Some(GenerationEvent::Chunk(proto::GenerateStreamChunk {
            token_ids: ids.to_vec(),
            completion_tokens: ids.len() as u32,
            ..Default::default()
        })),
    };
    let mut terminal = complete(0, "length");
    if let Some(GenerationEvent::Complete(complete)) = &mut terminal.response {
        complete.completion_tokens = ids.len() as u32;
    }
    vec![chunk, terminal]
}

/// The streams whose end holds a byte after `t` when the limit ends them:
/// (ids, the text on the wire, whether the end releases a tail delta). A stray
/// <0xA9> ends as its replacement character, sent before the finish; a <0xF2>
/// the limit cut is the start of a character the model never finished, and
/// nothing stands for it.
const BYTE_FALLBACK_EOF_CASES: [(&[u32], &str, bool); 2] =
    [(&[1, 4], "t\u{FFFD}", true), (&[1, 2], "t", false)];

#[tokio::test]
async fn byte_fallback_chat_eof_emits_exact_text_before_finish() {
    for (ids, expected, tail) in BYTE_FALLBACK_EOF_CASES {
        let (stream, server) = scripted_stream(byte_fallback_eof_frames(ids), "0").await;
        let (tx, rx) = sse_channel();
        let mut spec = chat_spec(false);

        spec.expected_choices = 1;
        let result = processor()
            .process_streaming_chunks(
                stream,
                dispatch(),
                byte_fallback_tokenizer(),
                (None, None, false, false, true),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{ids:?}: {result:?}");
        assert_eq!(chat_text(&events, 0, "content"), expected, "{ids:?}");
        let content = events
            .iter()
            .position(|event| event["choices"][0]["delta"]["content"].as_str() == Some("\u{FFFD}"));
        let finish = events
            .iter()
            .position(|event| event["choices"][0]["finish_reason"].as_str() == Some("length"))
            .unwrap();
        if tail {
            assert!(content.unwrap() < finish, "{ids:?}");
        } else {
            assert_eq!(content, None, "{ids:?}");
        }
    }
}

#[tokio::test]
async fn byte_fallback_messages_eof_emits_exact_text_before_block_stop() {
    for (ids, expected, tail) in BYTE_FALLBACK_EOF_CASES {
        let (stream, server) = scripted_stream(byte_fallback_eof_frames(ids), "0").await;
        let (tx, rx) = sse_channel();
        let spec = messages_spec(false);
        let result = processor()
            .process_messages_streaming_chunks(
                stream,
                dispatch(),
                byte_fallback_tokenizer(),
                (None, None, false, false, true),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{ids:?}: {result:?}");
        let text: String = events
            .iter()
            .filter_map(|event| event["delta"]["text"].as_str())
            .collect();
        assert_eq!(text, expected, "{ids:?}");
        let content = events
            .iter()
            .position(|event| event["delta"]["text"].as_str() == Some("\u{FFFD}"));
        let stop = events
            .iter()
            .position(|event| event["type"].as_str() == Some("content_block_stop"))
            .unwrap();
        if tail {
            assert!(content.unwrap() < stop, "{ids:?}");
        } else {
            assert_eq!(content, None, "{ids:?}");
        }
        assert!(events.iter().any(|event| event["type"] == "message_stop"));
    }
}

/// What the stop decoder streams for `ids` on its own (complete characters as
/// they close, a stray byte at the end as its replacement character, nothing
/// for a character the end cut): the gateway must put exactly this on the wire.
fn streamed_text(tokenizer: &Arc<dyn Tokenizer>, ids: &[u32]) -> String {
    let mut decoder = StopSequenceDecoder::new(
        tokenizer.clone(),
        llm_tokenizer::StopSequenceConfig::default(),
        true,
    );
    let mut text = String::new();
    for &id in ids {
        if let SequenceDecoderOutput::Text(delta) = decoder.process_token(id).unwrap() {
            text.push_str(&delta);
        }
    }
    if let SequenceDecoderOutput::Text(delta) = decoder.finish().unwrap() {
        text.push_str(&delta);
    }
    text
}

fn byte_fallback_chunks(ids: &[u32]) -> Vec<proto::GenerateResponse> {
    ids.iter()
        .map(|id| proto::GenerateResponse {
            response: Some(GenerationEvent::Chunk(proto::GenerateStreamChunk {
                token_ids: vec![*id],
                completion_tokens: 1,
                ..Default::default()
            })),
        })
        .collect()
}

pub(super) fn byte_fallback_reasoning_tokenizer() -> Arc<dyn Tokenizer> {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), serde_json::json!(0));
    for byte in 0u32..=255 {
        vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 1));
    }
    vocab.insert("<think>".into(), serde_json::json!(257));
    vocab.insert("</think>".into(), serde_json::json!(258));
    vocab.insert("de".into(), serde_json::json!(259));
    let definition = serde_json::json!({
        "version":"1.0", "added_tokens":[],
        "model":{"type":"WordLevel", "unk_token":"[UNK]", "vocab":vocab},
        "decoder":{"type":"Sequence", "decoders":[{"type":"ByteFallback"}, {"type":"Fuse"}]}
    });
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), serde_json::to_vec(&definition).unwrap()).unwrap();
    Arc::new(llm_tokenizer::HuggingFaceTokenizer::from_file(file.path().to_str().unwrap()).unwrap())
}

pub(crate) fn response_processor() -> ResponseProcessor {
    ResponseProcessor::new()
}

/// The Messages response spec of a plain text turn: thinking on or off, no
/// tools, no stops. The streaming tests that want nothing else build theirs here.
pub(crate) fn messages_spec(thinking: bool) -> MessagesResponseSpec {
    let mut body = serde_json::json!({"model":"eof-test","messages":[],"max_tokens":4096});
    if thinking {
        body["thinking"] = serde_json::json!({"type":"enabled", "budget_tokens":1024});
    }
    let request = serde_json::from_value(body).expect("messages request");
    messages_with_format(&request, None, Some("qwen3"), "")
}

#[tokio::test]
async fn byte_fallback_chat_transport_eof_preserves_text_without_finish() {
    let tokenizer = byte_fallback_tokenizer();
    for ids in [vec![1], vec![1, 2]] {
        for status in ["0", "13"] {
            let (stream, server) = scripted_stream(byte_fallback_chunks(&ids), status).await;
            let (tx, rx) = sse_channel();
            let mut spec = chat_spec(false);

            spec.expected_choices = 1;
            let result = processor()
                .process_streaming_chunks(
                    stream,
                    dispatch(),
                    tokenizer.clone(),
                    (None, None, false, false, true),
                    spec,
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            let events = collect_events(rx).await;
            server.abort();
            assert_eq!(result.is_ok(), status == "0", "{result:?}");
            // `t` streamed with its chunk either way; the unfinished byte is
            // released only by a clean end of input, never by a cut.
            assert_eq!(
                chat_text(&events, 0, "content"),
                if status == "0" {
                    streamed_text(&tokenizer, &ids)
                } else {
                    "t".to_string()
                }
            );
            assert!(events
                .iter()
                .all(|event| event["choices"][0]["finish_reason"].is_null()));
            assert!(events.iter().all(|event| !event["usage"].is_object()));
        }
    }
}

#[tokio::test]
async fn byte_fallback_chat_transport_eof_reports_local_stop_without_input_usage() {
    let tokenizer = byte_fallback_reasoning_tokenizer();
    for prefix in ["", "t"] {
        let source = format!("{prefix}é");
        let ids: Vec<_> = source.bytes().map(|byte| u32::from(byte) + 1).collect();
        assert_eq!(tokenizer.decode(&ids, true).unwrap(), source);
        for status in ["0", "13"] {
            let (stream, server) = scripted_stream(byte_fallback_chunks(&ids), status).await;
            let (tx, rx) = sse_channel();
            let mut spec = chat_spec(false);

            spec.expected_choices = 1;
            let result = processor()
                .process_streaming_chunks(
                    stream,
                    dispatch(),
                    tokenizer.clone(),
                    (
                        Some(StringOrArray::Array(vec!["é".into()])),
                        None,
                        false,
                        false,
                        true,
                    ),
                    spec,
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            let events = collect_events(rx).await;
            server.abort();
            assert_eq!(result.is_ok(), status == "0", "{result:?}");
            assert_eq!(chat_text(&events, 0, "content"), prefix);
            let finishes: Vec<_> = events
                .iter()
                .filter(|event| !event["choices"][0]["finish_reason"].is_null())
                .collect();
            if status == "0" {
                assert_eq!(finishes.len(), 1, "{events:?}");
                assert_eq!(finishes[0]["choices"][0]["finish_reason"], "stop");
                assert_eq!(finishes[0]["choices"][0]["matched_stop"], "é");
            } else {
                assert!(finishes.is_empty(), "{events:?}");
            }
            assert!(events.iter().all(|event| !event["usage"].is_object()));
        }
    }
}

#[tokio::test]
async fn byte_fallback_messages_transport_eof_preserves_text_without_input_usage() {
    let tokenizer = byte_fallback_tokenizer();
    for ids in [vec![1], vec![1, 2]] {
        let (stream, server) = scripted_stream(byte_fallback_chunks(&ids), "0").await;
        let (tx, rx) = sse_channel();
        let result = processor()
            .process_messages_streaming_chunks(
                stream,
                dispatch(),
                tokenizer.clone(),
                (None, None, false, false, true),
                messages_spec(false),
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        let text: String = events
            .iter()
            .filter_map(|event| event["delta"]["text"].as_str())
            .collect();
        assert_eq!(text, streamed_text(&tokenizer, &ids));
        let final_delta = events
            .iter()
            .find(|event| event["type"] == "message_delta")
            .unwrap();
        // Messages already closes its public lifecycle on EOF, but only
        // Complete supplies an authoritative input count.
        assert!(
            final_delta["usage"]["input_tokens"].is_null(),
            "{final_delta}"
        );
    }
}

#[tokio::test]
async fn byte_fallback_messages_transport_eof_reports_local_stop_with_the_chunk_counts() {
    let tokenizer = byte_fallback_reasoning_tokenizer();
    let ids = [0xC3 + 1, 0xA9 + 1];
    assert_eq!(tokenizer.decode(&ids, true).unwrap(), "é");
    let (stream, server) = scripted_stream(byte_fallback_chunks(&ids), "0").await;
    let (tx, rx) = sse_channel();
    let result = processor()
        .process_messages_streaming_chunks(
            stream,
            dispatch(),
            tokenizer,
            (
                Some(StringOrArray::Array(vec!["é".into()])),
                None,
                false,
                false,
                true,
            ),
            messages_spec(false),
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    assert!(events.iter().all(|event| event["delta"]["text"].is_null()));
    let final_delta = events
        .iter()
        .find(|event| event["type"] == "message_delta")
        .unwrap();
    assert_eq!(final_delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(final_delta["delta"]["stop_sequence"], "é");
    // The gateway's own stop closed the message with the counts of the chunk
    // it matched in (these frames carry none), as settled as a Complete's.
    assert_eq!(final_delta["usage"]["input_tokens"], 0, "{final_delta}");
}

#[tokio::test]
async fn byte_fallback_completion_transport_eof_preserves_text_without_complete() {
    let tokenizer = byte_fallback_tokenizer();
    let request: openai_protocol::completion::CompletionRequest = serde_json::from_value(
        serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true, "ignore_eos":true}),
    )
    .unwrap();
    let spec = CompletionResponseSpec::new(&request, Vec::new());
    for ids in [vec![1], vec![1, 2]] {
        let (stream, server) = scripted_stream(byte_fallback_chunks(&ids), "0").await;
        let (tx, rx) = sse_channel();
        let result = processor()
            .process_completion_streaming_chunks(
                stream,
                dispatch(),
                tokenizer.clone(),
                (None, None, false, false, true),
                &spec,
                "",
                0,
                &tx,
                None,
            )
            .await
            .unwrap();
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        let text: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, streamed_text(&tokenizer, &ids));
        assert!(!result.saw_complete);
        assert_eq!(result.prompt_tokens, 0);
        assert!(events
            .iter()
            .all(|event| event["choices"][0]["finish_reason"].is_null()));
        assert!(events.iter().all(|event| !event["usage"].is_object()));
    }
}

#[tokio::test]
async fn byte_fallback_completion_transport_eof_reports_local_stop_without_complete() {
    let tokenizer = byte_fallback_reasoning_tokenizer();
    let request: openai_protocol::completion::CompletionRequest = serde_json::from_value(
        serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true,
                         "ignore_eos":true, "suffix":"requested-suffix"}),
    )
    .unwrap();
    let spec = CompletionResponseSpec::new(&request, Vec::new());
    for prefix in ["", "t"] {
        let source = format!("{prefix}é");
        let ids: Vec<_> = source.bytes().map(|byte| u32::from(byte) + 1).collect();
        assert_eq!(tokenizer.decode(&ids, true).unwrap(), source);
        for status in ["0", "13"] {
            let (stream, server) = scripted_stream(byte_fallback_chunks(&ids), status).await;
            let (tx, rx) = sse_channel();
            let result = processor()
                .process_completion_streaming_chunks(
                    stream,
                    dispatch(),
                    tokenizer.clone(),
                    (
                        Some(StringOrArray::Array(vec!["é".into()])),
                        None,
                        false,
                        false,
                        true,
                    ),
                    &spec,
                    "",
                    0,
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            let events = collect_events(rx).await;
            server.abort();
            assert_eq!(result.is_ok(), status == "0", "{:?}", result.as_ref().err());
            let text: String = events
                .iter()
                .filter_map(|event| event["choices"][0]["text"].as_str())
                .collect();
            // The stop fires as soon as its character is complete, before the
            // stream ends either way: text, suffix and finish are the same.
            assert_eq!(text, format!("{prefix}requested-suffix"));
            let finishes: Vec<_> = events
                .iter()
                .filter_map(|event| event["choices"][0]["finish_reason"].as_str())
                .collect();
            assert_eq!(finishes, ["stop"], "{events:?}");
            if status == "0" {
                // The gateway's own stop closed the choice with the counts of
                // the chunk it matched in (these frames carry none), as
                // settled as a Complete's.
                let outcome = result.unwrap();
                assert!(outcome.saw_complete);
                assert_eq!(outcome.prompt_tokens, 0);
            }
            assert!(events.iter().all(|event| !event["usage"].is_object()));
        }
    }
}

#[tokio::test]
async fn byte_fallback_messages_complete_counts_held_thinking_tokens() {
    let ids = [257, u32::from(b't') + 1, u32::from(b't') + 1];
    let mut frames = byte_fallback_chunks(&ids);
    let mut last = complete(0, "length");
    if let Some(GenerationEvent::Complete(complete)) = &mut last.response {
        complete.completion_tokens = ids.len() as u32;
    }
    frames.push(last);
    let (stream, server) = scripted_stream(frames, "0").await;
    let (tx, rx) = sse_channel();
    let result = processor()
        .process_messages_streaming_chunks(
            stream,
            dispatch(),
            byte_fallback_reasoning_tokenizer(),
            (None, None, false, false, true),
            messages_spec(true),
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    let thinking: String = events
        .iter()
        .filter_map(|event| event["delta"]["thinking"].as_str())
        .collect();
    assert_eq!(thinking, "tt");
    let final_delta = events
        .iter()
        .find(|event| event["type"] == "message_delta")
        .unwrap();
    assert_eq!(
        final_delta["usage"]["output_tokens_details"]["thinking_tokens"],
        2
    );
    assert_eq!(final_delta["usage"]["output_tokens"], 3);
}

#[tokio::test]
async fn byte_fallback_unary_valid_reasoning_counts_original_tokens() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(llm_tokenizer::CachedTokenizer::new(
        byte_fallback_reasoning_tokenizer(),
        llm_tokenizer::CacheConfig::default(),
    ));
    let processor = response_processor();
    for ids in [
        b"<think>ab</think>de"
            .iter()
            .map(|byte| u32::from(*byte) + 1)
            .collect(),
        vec![257, u32::from(b'a') + 1, u32::from(b'b') + 1, 258, 259],
    ] {
        let complete = proto::GenerateComplete {
            output_ids: ids.clone(),
            prompt_tokens: 1,
            completion_tokens: ids.len() as u32,
            finish_reason: "length".into(),
            ..Default::default()
        };
        let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, true);
        let (choice, reasoning_tokens) = processor
            .process_single_choice(
                "test-request",
                &ProtoGenerateComplete::Vllm(Box::new(complete.clone())),
                0,
                &chat_spec(false),
                "eof-test",
                &tokenizer,
                &mut decoder,
            )
            .await
            .unwrap();
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("ab"));
        assert_eq!(choice.message.content.as_deref(), Some("de"));
        assert_eq!(reasoning_tokens, 2);
        let frame = proto::GenerateResponse {
            response: Some(GenerationEvent::Complete(complete)),
        };
        let (stream, server) = scripted_stream(vec![frame], "0").await;
        let (message, _) = processor
            .process_non_streaming_messages_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                messages_spec(true),
                dispatch(),
                &mut decoder,
            )
            .await
            .unwrap_or_else(|response| panic!("{}", response.status()));
        server.abort();
        let message = serde_json::to_value(message).unwrap();
        assert_eq!(message["content"][0]["thinking"], "ab");
        assert_eq!(message["content"][1]["text"], "de");
        assert_eq!(
            message["usage"]["output_tokens_details"]["thinking_tokens"],
            2
        );
    }
}

#[tokio::test]
async fn non_byte_fallback_held_stop_keeps_original_reasoning_accounting() {
    let native = Arc::new(CharacterTokenizer::default());
    let tokenizer: Arc<dyn Tokenizer> = native.clone();
    let ids: Vec<_> = "<think>abST".chars().map(u32::from).collect();
    let mut decoder = StopSequenceDecoder::new(
        tokenizer.clone(),
        llm_tokenizer::StopSequenceConfig::default().with_stop_sequence("STOP"),
        false,
    );
    let outputs = decoder.process_tokens(&ids).unwrap();
    assert!(outputs
        .iter()
        .any(|output| matches!(output, SequenceDecoderOutput::Held)));
    assert!(!tokenizer.uses_byte_fallback());
    let complete = ProtoGenerateComplete::Vllm(Box::new(proto::GenerateComplete {
        output_ids: ids,
        finish_reason: "length".into(),
        ..Default::default()
    }));
    let processor = ResponseProcessor::new();
    let (choice, reasoning_tokens) = processor
        .process_single_choice(
            "test-request",
            &complete,
            0,
            &chat_spec(false),
            "eof-test",
            &tokenizer,
            &mut decoder,
        )
        .await
        .unwrap();
    assert_eq!(choice.message.reasoning_content.as_deref(), Some("abST"));
    assert_eq!(reasoning_tokens, 4);
    assert_eq!(native.eager_steps.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn byte_fallback_unary_malformed_tail_retains_canonical_reasoning() {
    // A malformed final byte: batch decoding turns "de" + the byte into three
    // replacement characters. The response keeps "de" and ends with one for a
    // stray <0xA9>, with nothing for a <0xF2> the limit cut (the start of a
    // character the model never finished).
    let tokenizer = byte_fallback_reasoning_tokenizer();
    for (last, expected) in [(0xA9, "de\u{FFFD}"), (0xF2, "de")] {
        let ids = [
            257,
            u32::from(b'a') + 1,
            u32::from(b'b') + 1,
            258,
            u32::from(b'd') + 1,
            u32::from(b'e') + 1,
            last + 1,
        ];
        let canonical = tokenizer.decode(&ids, true).unwrap();
        assert_eq!(canonical, "<think>ab</think>���");
        let processor = ResponseProcessor::new();
        let complete = ProtoGenerateComplete::Vllm(Box::new(proto::GenerateComplete {
            output_ids: ids.to_vec(),
            finish_reason: "length".into(),
            ..Default::default()
        }));
        let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, true);
        let (choice, _) = processor
            .process_single_choice(
                "test-request",
                &complete,
                0,
                &chat_spec(false),
                "eof-test",
                &tokenizer,
                &mut decoder,
            )
            .await
            .unwrap();
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("ab"));
        // "de" streams as it decodes; batch decoding would rewrite it as well.
        assert_eq!(
            choice.message.content.as_deref(),
            Some(expected),
            "{last:#X}"
        );
    }
}

#[tokio::test]
async fn chat_role_chunk_goes_out_on_the_first_engine_output() {
    // The engine's first output carries nothing visible (as a special token the
    // decoder skips does); the first visible text is held back behind the gate.
    let (gate_tx, gate_rx) = oneshot::channel();
    let (stream, server) = gated_stream(
        vec![chunk(0, "")],
        gate_rx,
        vec![chunk(0, "hi"), complete(0, "stop")],
        "0",
    )
    .await;
    let (tx, mut rx) = sse_channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "bounded test fixture; the task ends with the stream"
    )]
    let task = tokio::spawn(async move {
        let result = processor()
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                chat_spec(false),
                &tx,
                None,
            )
            .await;
        drop(tx);
        result
    });
    // The role chunk opens the choice on the engine's first output, not on
    // its first visible text one step later.
    let first = timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("the role chunk arrives before any visible text")
        .expect("stream open")
        .expect("successful SSE write");
    let text = std::str::from_utf8(&first).expect("UTF-8 SSE");
    let data = text.trim().strip_prefix("data: ").expect("SSE data line");
    let event: Value = serde_json::from_str(data).expect("SSE JSON");
    assert_eq!(event["choices"][0]["delta"]["role"], "assistant");
    // The role chunk carries an empty content, the shape the engines' own
    // servers send (role once, content ""), not a null.
    assert_eq!(event["choices"][0]["delta"]["content"], "");
    gate_tx.send(()).expect("open the gate");
    let events = collect_events(rx).await;
    task.await.expect("stream task").expect("stream processed");
    assert_eq!(chat_text(&events, 0, "content"), "hi");
    server.abort();
}

/// Per choice, the role and finish reason of each of its deltas, in stream
/// order.
pub(crate) fn choice_trail(events: &[Value], index: u32) -> Vec<(Option<&str>, Option<&str>)> {
    events
        .iter()
        .filter_map(|event| {
            let choice = event["choices"].get(0)?;
            (choice["index"] == index).then(|| {
                (
                    choice["delta"]["role"].as_str(),
                    choice["finish_reason"].as_str(),
                )
            })
        })
        .collect()
}

#[tokio::test]
async fn chat_lone_complete_opens_the_choice_before_its_finish() {
    // The engine's only output for the choice is its Complete (a completion
    // with no tokens): the role chunk still opens the choice and the finish
    // chunk ends it, as when a first Chunk opens it.
    let (result, events) = chat_events(vec![complete(0, "stop")], false, "0").await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        choice_trail(&events, 0),
        vec![(Some("assistant"), None), (None, Some("stop"))],
        "{events:?}"
    );
    assert_eq!(chat_text(&events, 0, "content"), "");
}

#[tokio::test]
async fn chat_lone_complete_opens_its_choice_among_others() {
    // One of two choices produces no tokens: its Complete opens it, the other
    // choice's stream is as before, and no choice gets its role twice.
    let (result, events) = chat_events(
        vec![chunk(0, "hi"), complete(0, "stop"), complete(1, "stop")],
        false,
        "0",
    )
    .await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        choice_trail(&events, 1),
        vec![(Some("assistant"), None), (None, Some("stop"))],
        "{events:?}"
    );
    let trail = choice_trail(&events, 0);
    assert_eq!(
        trail.first(),
        Some(&(Some("assistant"), None)),
        "{events:?}"
    );
    assert_eq!(trail.last(), Some(&(None, Some("stop"))), "{events:?}");
    assert_eq!(trail.iter().filter(|(role, _)| role.is_some()).count(), 1);
    assert_eq!(chat_text(&events, 0, "content"), "hi");
    assert_eq!(chat_text(&events, 1, "content"), "");
}

#[tokio::test]
async fn the_rendered_prompt_rides_the_first_opening_chunk_alone() {
    // Two choices open, the second one first: the chunk that opens it is the
    // stream's first and carries the prompt the request asked back; the chunk
    // that opens the other choice carries none, and no later chunk does.
    let mut spec = chat_spec(false);
    spec.prompt_text = Some("user: hi\nassistant: ".to_string());
    let (result, events) = chat_events_with_spec(
        vec![
            chunk(1, "b"),
            chunk(0, "a"),
            complete(1, "stop"),
            complete(0, "stop"),
        ],
        spec,
        "0",
    )
    .await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        events[0]["prompt_text"], "user: hi\nassistant: ",
        "{events:?}"
    );
    assert_eq!(events[0]["choices"][0]["index"], 1, "{events:?}");
    assert_eq!(
        choice_trail(&events, 0).first(),
        Some(&(Some("assistant"), None)),
        "{events:?}"
    );
    assert!(
        events[1..]
            .iter()
            .all(|event| event.get("prompt_text").is_none()),
        "{events:?}"
    );
    // The chunk with the prompt opens its choice with the whole opening
    // delta, as the chunk that opens the other choice does.
    let plain_opener = events[1..]
        .iter()
        .find(|event| event["choices"][0]["index"] == 0)
        .expect("the other choice opens");
    assert_eq!(
        events[0]["choices"][0]["delta"], plain_opener["choices"][0]["delta"],
        "{events:?}"
    );
}

/// The rendered prompt's chunk is a frame of its own, the body's first, and
/// the first token's frame behind it still reaches the connection before the
/// reading runs on into a burst: the body yields for its first frame alone,
/// so the reading yields twice at the first token's hand-off and the
/// connection's next pull is pending. With one yield that pull would run the
/// reading on through the engine messages ready behind the first token and
/// return the burst's frame instead. A first token's frame that reaches the
/// flush bound leaves from inside its turn, and is handed off as the small
/// one is. Behind a first output that writes no byte the prompt's frame has
/// left where it was sent, so it does not pass for the first token's frame.
#[tokio::test]
async fn the_first_tokens_frame_behind_the_prompts_is_pending_before_the_burst_is_read() {
    for mut script in [
        vec![chunk(0, "a")],
        vec![chunk(0, &"a".repeat(CHUNK_FLUSH_BYTES))],
        vec![chunk_of_ids(0, Vec::new()), chunk(0, "a")],
    ] {
        // The chunks are ready at once: the first token, then a burst
        // behind it.
        script.extend([
            chunk(0, "b"),
            chunk(0, "c"),
            chunk(0, "d"),
            complete(0, "stop"),
        ]);
        let (stream, server) = scripted_stream(script, "0").await;
        let (tx, rx) = driven_channel();
        let processor = processor();
        let mut spec = chat_spec(false);
        spec.prompt_text = Some("user: hi\nassistant: ".to_string());
        let reading = async move {
            let result = processor
                .process_streaming_chunks(
                    stream,
                    dispatch(),
                    Arc::new(CharacterTokenizer::default()),
                    (None, None, false, false, false),
                    spec,
                    &tx,
                    None,
                )
                .await;
            assert!(result.is_ok(), "{result:?}");
            ReadingEnd::Complete
        };
        let mut body = DrivenBody::new(Box::pin(reading), rx);
        // The prompt's chunk (the body's own yield follows it), then the first
        // token's frame.
        let mut frames = Vec::new();
        loop {
            let frame = body
                .next()
                .await
                .expect("the body ends only after the first token")
                .expect("a write");
            let text = String::from_utf8(frame.to_vec()).expect("text");
            let first_token = text.contains(r#""content":"a"#);
            frames.push(text);
            if first_token {
                break;
            }
        }
        assert_eq!(
            frames.len(),
            2,
            "the prompt's chunk, then the first token's frame: {frames:?}"
        );
        assert!(
            frames[0].contains(r#""prompt_text":"user: hi\nassistant: ""#)
                && frames[0].contains(r#""role":"assistant""#),
            "the body's first frame opens the choice with the prompt: {frames:?}"
        );
        assert!(
            !frames[1].contains("prompt_text"),
            "the first token's frame carries no prompt: {frames:?}"
        );
        // The pull after it: pending, so the connection writes the first
        // token's frame before the reading runs on. With one yield at the
        // hand-off it is the burst's frame.
        let next = pull(&mut body).await;
        assert!(
            next.is_pending(),
            "the pull after the first token's frame must be pending, not a frame: {next:?}"
        );
        let rest: Vec<String> = body
            .map(|frame| String::from_utf8(frame.expect("a write").to_vec()).expect("text"))
            .collect()
            .await;
        server.abort();
        assert!(
            rest.iter().any(|frame| frame.contains(r#""content":"b""#)),
            "the burst follows: {rest:?}"
        );
        assert!(
            rest.iter().all(|frame| !frame.contains("prompt_text")),
            "no later frame carries the prompt: {rest:?}"
        );
    }
}

#[tokio::test]
async fn chat_lone_complete_role_chunk_reports_the_completes_usage() {
    // With continuous usage, the role chunk a lone Complete opens the choice
    // with carries the Complete's counts, as a first Chunk's carries that
    // chunk's: the prompt is known by the time the choice opens.
    let request = serde_json::json!({
        "model": "eof-test", "messages": [], "stream": true,
        "stream_options": {"include_usage": true, "continuous_usage_stats": true}
    });
    let spec = ChatResponseSpec::from(
        &serde_json::from_value::<ChatCompletionRequest>(request).expect("chat request"),
    );
    let (result, events) =
        chat_events_with_spec(vec![complete_with_prompt(0, "stop", 7)], spec, "0").await;
    assert!(result.is_ok(), "{result:?}");
    let role_chunk = events
        .iter()
        .find(|event| event["choices"][0]["delta"]["role"] == "assistant")
        .expect("the role chunk");
    assert_eq!(role_chunk["usage"]["prompt_tokens"], 7, "{events:?}");
}

#[tokio::test]
async fn chat_eof_preserves_reasoning_and_normal_tails_per_choice() {
    for send_complete in [true, false] {
        let mut responses = vec![
            chunk(0, "<think>first"),
            chunk(1, "answer"),
            chunk(0, "</thi"),
            chunk(1, "<thi"),
        ];
        if send_complete {
            responses.extend([complete(1, "stop"), complete(0, "length")]);
        }
        let (result, events) = chat_events(responses, false, "0").await;
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(chat_text(&events, 0, "reasoning_content"), "first</thi");
        assert_eq!(chat_text(&events, 0, "content"), "");
        assert_eq!(chat_text(&events, 1, "content"), "answer<thi");
        assert_eq!(chat_text(&events, 1, "reasoning_content"), "");
        for index in [0, 1] {
            let mut finished = false;
            for event in &events {
                let choice = &event["choices"][0];
                if choice["index"] == index {
                    if !choice["finish_reason"].is_null() {
                        finished = true;
                        assert_eq!(
                            choice["finish_reason"],
                            if index == 0 { "length" } else { "stop" }
                        );
                    } else if choice["delta"]["content"].is_string()
                        || choice["delta"]["reasoning_content"].is_string()
                    {
                        assert!(!finished, "tail emitted after choice finished: {events:?}");
                    }
                }
            }
            assert_eq!(finished, send_complete);
        }
    }
}

/// A stream carries `role` once, in the first delta the OpenAI API opens a
/// text stream with (`{"role": "assistant", "content": "", "refusal": null}`,
/// whether the model then answers with text, reasoning or a tool call it
/// chose itself); later deltas carry neither the role nor a
/// `reasoning_content: null` placeholder.
#[tokio::test]
async fn chat_stream_sends_role_once_in_an_empty_first_content_delta() {
    let text = vec![chunk(0, "Hi"), chunk(0, "!"), complete(0, "stop")];
    let reasoning = vec![chunk(0, "<think>why</think>answer"), complete(0, "stop")];
    let tool = vec![
        chunk(0, r#"{"name": "lookup", "arguments": {}}"#),
        complete(0, "stop"),
    ];
    for (frames, with_tools, content) in [
        (text, false, "Hi!"),
        (reasoning, false, "answer"),
        (tool, true, ""),
    ] {
        let (result, events) = chat_events(frames, with_tools, "0").await;
        assert!(result.is_ok(), "{result:?}");
        let deltas: Vec<&Value> = events
            .iter()
            .filter(|event| event["choices"][0]["index"] == 0)
            .map(|event| &event["choices"][0]["delta"])
            .collect();
        assert!(deltas.len() > 2, "{events:?}");
        assert_eq!(
            deltas[0],
            &serde_json::json!({"role": "assistant", "content": "", "refusal": null}),
            "{events:?}"
        );
        for delta in &deltas[1..] {
            assert!(delta.get("role").is_none(), "role repeated: {events:?}");
            assert!(
                delta.get("refusal").is_none(),
                "refusal repeated: {events:?}"
            );
            assert!(
                delta.get("reasoning_content").is_none_or(Value::is_string),
                "null reasoning placeholder: {events:?}"
            );
        }
        assert_eq!(chat_text(&events, 0, "content"), content, "{events:?}");
        assert_eq!(
            deltas.iter().any(|delta| delta["tool_calls"].is_array()),
            with_tools,
            "{events:?}"
        );
    }
}

/// A request that forces a tool call (`tool_choice: "required"`, a named
/// function) opens as the OpenAI API opens a tool-call stream:
/// `{"role": "assistant", "content": null}`, no `refusal`; the opening chunk
/// still goes out on the engine's first output.
#[tokio::test]
async fn chat_stream_opens_a_forced_tool_call_with_a_null_content() {
    for tool_choice in [
        serde_json::json!("required"),
        serde_json::json!({"type": "function", "function": {"name": "lookup"}}),
    ] {
        let frames = vec![
            chunk(0, r#"{"name": "lookup", "arguments": {}}"#),
            complete(0, "stop"),
        ];
        let spec = chat_spec_with(true, Some(tool_choice.clone()), "json");
        let (result, events) = chat_events_with_spec(frames, spec, "0").await;
        assert!(result.is_ok(), "{result:?}");
        let first = &events[0]["choices"][0];
        assert_eq!(first["index"], 0, "{events:?}");
        assert_eq!(
            first["delta"],
            serde_json::json!({"role": "assistant", "content": null}),
            "{tool_choice}: {events:?}"
        );
        assert!(first["logprobs"].is_null() && first["finish_reason"].is_null());
    }
}

#[tokio::test]
async fn chat_empty_decoder_eof_does_not_invent_a_forced_tool_call() {
    for with_complete in [false, true] {
        let mut frames = vec![chunk(0, "STOP")];
        if with_complete {
            frames.push(complete(0, "stop"));
        }
        let (stream, server) = scripted_stream(frames, "0").await;
        let (tx, rx) = sse_channel();
        let mut spec = chat_spec_with(
            true,
            Some(serde_json::json!({"type":"function", "function":{"name":"lookup"}})),
            "json",
        );

        spec.expected_choices = 1;
        let result = processor()
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (
                    Some(StringOrArray::Array(vec!["STOP".into()])),
                    None,
                    false,
                    false,
                    true,
                ),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(chat_text(&events, 0, "content"), "");
        assert!(
            events.iter().all(|event| {
                let choice = &event["choices"][0];
                choice["delta"]["tool_calls"].is_null() && choice["finish_reason"] != "tool_calls"
            }),
            "{events:?}"
        );
    }
}

#[tokio::test]
async fn chat_eof_tail_passes_through_buffered_tool_text_in_order() {
    let (result, events) = chat_events(
        vec![chunk(0, "["), chunk(0, "<"), complete(0, "stop")],
        true,
        "0",
    )
    .await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(chat_text(&events, 0, "content"), "[<");
    assert!(events
        .iter()
        .all(|event| event["choices"][0]["delta"]["tool_calls"].is_null()));
}

/// The Kimi K3 parsers on an output `max_tokens` cuts inside the turn's closing
/// structure: no marker reaches the content, streamed or whole.
#[tokio::test]
async fn kimi_k3_cut_inside_the_closing_structure_keeps_the_markers_out_of_content() {
    // Thinking off: the prompt opened the response channel; the model answers and
    // closes the turn, one marker a token. Cut after 8 of the 10 tokens the client
    // used to receive `Pong.<|close|>message` (smg-lab #115); after 6, and at the
    // natural end, `Pong.`.
    let tokens = [
        "P",
        "ong",
        ".",
        "<|close|>",
        "response",
        "<|sep|>",
        "<|close|>",
        "message",
        "<|sep|>",
    ];
    for (cut, finish) in [(6, "length"), (8, "length"), (9, "stop")] {
        let text: String = tokens[..cut].concat();
        let spec = || {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model":"eof-test","messages":[],"separate_reasoning":true
            }))
            .unwrap();
            chat_with_format(
                &request,
                Some("kimi_k3"),
                Some("kimi_k3"),
                "<|open|>response<|sep|>",
                false,
            )
        };
        // Streamed, a chunk per token.
        let mut frames: Vec<_> = tokens[..cut].iter().map(|token| chunk(0, token)).collect();
        frames.push(complete(0, finish));
        let (stream, server) = scripted_stream(frames, "0").await;
        let (tx, rx) = sse_channel();
        let processor = StreamingProcessor::new("vllm");
        let result = processor
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                spec(),
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(
            chat_text(&events, 0, "content"),
            "Pong.",
            "streamed, cut after {cut} tokens"
        );
        assert_eq!(chat_text(&events, 0, "reasoning_content"), "");
        assert!(
            events
                .iter()
                .any(|event| event["choices"][0]["finish_reason"] == finish),
            "{events:?}"
        );
        // Whole, the non-streaming path.
        let mut last = complete(0, finish);
        if let Some(GenerationEvent::Complete(complete)) = &mut last.response {
            complete.output_ids = text.chars().map(u32::from).collect();
        }
        let (stream, server) = scripted_stream(vec![chunk(0, &text), last], "0").await;
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
        let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
        let (response, _) = ResponseProcessor::new()
            .process_non_streaming_chat_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                spec(),
                dispatch(),
                tokenizer,
                &mut decoder,
                false,
            )
            .await
            .unwrap_or_else(|response| panic!("{}", response.status()));
        server.abort();
        let response = serde_json::to_value(response).unwrap();
        assert_eq!(
            response["choices"][0]["message"]["content"], "Pong.",
            "whole, cut after {cut} tokens"
        );
        assert_eq!(response["choices"][0]["finish_reason"], finish);
    }
}

#[tokio::test]
async fn chat_stream_error_does_not_flush_a_success_tail() {
    let (result, events) = chat_events(
        vec![chunk(0, "<think>first"), chunk(0, "</thi")],
        false,
        "13",
    )
    .await;
    assert!(result.is_err());
    assert_eq!(chat_text(&events, 0, "reasoning_content"), "first");
    assert!(events
        .iter()
        .all(|event| event["choices"][0]["finish_reason"].is_null()));
}

/// Token logprobs reach the client on reasoning deltas as they do on content
/// deltas: a chunk whose text is all reasoning carries its logprobs there.
#[tokio::test]
async fn chat_stream_keeps_logprobs_on_reasoning_deltas() {
    let (result, events) = chat_events(
        vec![
            chunk_with_logprobs(0, "<think>why"),
            chunk_with_logprobs(0, "</think>ok"),
            complete(0, "stop"),
        ],
        false,
        "0",
    )
    .await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(chat_text(&events, 0, "reasoning_content"), "why");
    assert_eq!(chat_text(&events, 0, "content"), "ok");
    let mut with_text = 0;
    for event in &events {
        let choice = &event["choices"][0];
        let delta = &choice["delta"];
        let has_text = delta["reasoning_content"].is_string()
            || delta["content"]
                .as_str()
                .is_some_and(|text| !text.is_empty());
        if has_text {
            with_text += 1;
            assert!(
                choice["logprobs"]["content"]
                    .as_array()
                    .is_some_and(|items| !items.is_empty()),
                "text delta without logprobs: {event}"
            );
        }
    }
    assert!(with_text >= 2, "{events:?}");
}

/// For each event of choice 0 that carries logprobs: what its delta carries
/// (`reasoning`, `content`, `tool_calls` or `empty`) and the tokens of the
/// entries, joined.
pub(super) fn logprob_carriers(events: &[Value]) -> Vec<(&'static str, String)> {
    events
        .iter()
        .filter_map(|event| {
            let choice = &event["choices"][0];
            let items = choice["logprobs"]["content"].as_array()?;
            let delta = &choice["delta"];
            let kind = if delta["reasoning_content"].is_string() {
                "reasoning"
            } else if delta["content"]
                .as_str()
                .is_some_and(|text| !text.is_empty())
            {
                "content"
            } else if delta["tool_calls"].is_array() {
                "tool_calls"
            } else {
                "empty"
            };
            let tokens = items
                .iter()
                .filter_map(|item| item["token"].as_str())
                .collect();
            Some((kind, tokens))
        })
        .collect()
}

/// A chunk whose text makes no delta (the thinking opener alone, which the
/// reasoning parser consumes) still carries its logprobs, on a chunk with an
/// empty delta, as the engine's own server sends a step whose text made
/// none: the stream carries every generated token's entry once, in order.
#[tokio::test]
async fn chat_stream_carries_a_held_chunks_logprobs_on_an_empty_delta() {
    let (result, events) = chat_events(
        vec![
            chunk_with_logprobs(0, "<think>"),
            chunk_with_logprobs(0, "why</think>ok"),
            complete(0, "stop"),
        ],
        false,
        "0",
    )
    .await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(chat_text(&events, 0, "reasoning_content"), "why");
    assert_eq!(chat_text(&events, 0, "content"), "ok");
    assert_eq!(
        logprob_carriers(&events),
        [
            ("empty", "<think>".to_string()),
            ("reasoning", "why</think>ok".to_string()),
        ],
        "{events:?}"
    );
}

/// A chunk the tool parser turns into tool-call deltas carries its logprobs
/// on the first of them, as a content chunk does on its content delta.
#[tokio::test]
async fn chat_stream_keeps_logprobs_on_tool_call_deltas() {
    let frames = vec![
        chunk_with_logprobs(0, "<think>why</think>"),
        chunk_with_logprobs(0, TWO_CALLS[0]),
        complete(0, "stop"),
    ];
    let (stream, server) = scripted_stream(frames, "0").await;
    let (tx, rx) = sse_channel();
    let processor = StreamingProcessor::new("vllm");
    let result = processor
        .process_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            (None, None, false, false, false),
            chat_with_format(&serde_json::from_value(serde_json::json!({
                "model":"eof-test","messages":[],"separate_reasoning":true,
                "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]
            })).unwrap(), Some("qwen3"), None, "", false),
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(chat_text(&events, 0, "reasoning_content"), "why");
    assert!(!delta_tool_calls(&events).is_empty(), "{events:?}");
    assert_eq!(
        logprob_carriers(&events),
        [
            ("reasoning", "<think>why</think>".to_string()),
            ("tool_calls", TWO_CALLS[0].to_string()),
        ],
        "{events:?}"
    );
}

/// A unary response's logprobs are the engine's: one entry per generated
/// token in order, as the engine's own server returns them. The reasoning
/// and its delimiters, the content, and the tokens past the stop sequence
/// the gateway matched (generated and counted by the engine all the same)
/// are in the list, as the engine counted them; a stream stops sending at the
/// stop it matched, and each path matches its own `usage.completion_tokens`.
#[tokio::test]
async fn chat_unary_logprobs_cover_every_generated_token() {
    let text = "<think>why</think>okSTOPmore";
    let token_ids: Vec<u32> = text.chars().map(u32::from).collect();
    let mut last = complete(0, "stop");
    if let Some(GenerationEvent::Complete(complete)) = &mut last.response {
        complete.output_logprobs = Some(proto::OutputLogProbs {
            token_logprobs: (0..token_ids.len()).map(|i| -(i as f32)).collect(),
            token_ids: token_ids.clone(),
            top_logprobs: Vec::new(),
        });
        complete.output_ids = token_ids;
    }
    let (stream, server) = scripted_stream(vec![last], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let stop = Some(StringOrArray::String("STOP".to_string()));
    let mut decoder =
        utils::create_stop_decoder(&tokenizer, stop.as_ref(), None, false, false, false);
    let (response, _) = response_processor()
        .process_non_streaming_chat_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            chat_spec(false),
            dispatch(),
            tokenizer,
            &mut decoder,
            false,
        )
        .await
        .unwrap_or_else(|response| panic!("{}", response.status()));
    server.abort();
    let choice = &serde_json::to_value(response).unwrap()["choices"][0];
    assert_eq!(choice["message"]["reasoning_content"], "why");
    assert_eq!(choice["message"]["content"], "ok");
    let logprobs: Vec<(String, f64)> = choice["logprobs"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            (
                item["token"].as_str().unwrap().to_string(),
                item["logprob"].as_f64().unwrap(),
            )
        })
        .collect();
    let every_token: Vec<(String, f64)> = text
        .chars()
        .enumerate()
        .map(|(i, character)| (character.to_string(), -(i as f64)))
        .collect();
    assert_eq!(logprobs, every_token);
}

/// A unary response of reasoning and a tool call, with no content, keeps the
/// engine's whole list too (it kept none while the list was cut to the
/// content's tokens).
#[tokio::test]
async fn chat_unary_logprobs_of_a_tool_call_answer_cover_every_generated_token() {
    let text = r#"<think>why</think><tool_call>{"name":"lookup","arguments":{}}</tool_call>"#;
    let token_ids: Vec<u32> = text.chars().map(u32::from).collect();
    let mut last = complete(0, "stop");
    if let Some(GenerationEvent::Complete(complete)) = &mut last.response {
        complete.output_logprobs = Some(proto::OutputLogProbs {
            token_logprobs: vec![-0.5; token_ids.len()],
            token_ids: token_ids.clone(),
            top_logprobs: Vec::new(),
        });
        complete.output_ids = token_ids.clone();
    }
    let (stream, server) = scripted_stream(vec![last], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
    let (response, _) = ResponseProcessor::new()
        .process_non_streaming_chat_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            chat_spec_with(true, None, "qwen3"),
            dispatch(),
            tokenizer,
            &mut decoder,
            false,
        )
        .await
        .unwrap_or_else(|response| panic!("{}", response.status()));
    server.abort();
    let choice = &serde_json::to_value(response).unwrap()["choices"][0];
    assert_eq!(choice["message"]["reasoning_content"], "why", "{choice}");
    assert!(choice["message"]["content"].is_null(), "{choice}");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["name"], "lookup",
        "{choice}"
    );
    let logprobs = choice["logprobs"]["content"].as_array().unwrap();
    assert_eq!(logprobs.len(), token_ids.len(), "{choice}");
    for (entry, token) in logprobs.iter().zip(text.chars()) {
        assert_eq!(entry["token"], token.to_string(), "{choice}");
        assert_eq!(entry["logprob"], -0.5, "{choice}");
    }
}

#[tokio::test]
async fn chat_usage_chunk_excludes_unbilled_prompt_tokens() {
    for (unbilled, continuous) in [(0, false), (3, false), (0, true), (3, true)] {
        let mut first = chunk(0, "hi");
        if let Some(GenerationEvent::Chunk(chunk)) = &mut first.response {
            chunk.prompt_tokens = 10;
            chunk.cached_tokens = 10;
        }
        let mut last = complete_with_prompt(0, "stop", 10);
        if let Some(GenerationEvent::Complete(complete)) = &mut last.response {
            complete.cached_tokens = 10;
        }
        let (stream, server) = scripted_stream(vec![first, last], "0").await;
        let (tx, rx) = sse_channel();
        let request = serde_json::json!({
            "model": "eof-test", "messages": [], "stream": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": continuous}
        });
        let mut spec = ChatResponseSpec::from(
            &serde_json::from_value::<ChatCompletionRequest>(request).expect("chat request"),
        );
        spec.unbilled_prompt_tokens = unbilled;
        let result = processor()
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");

        let final_event = events.last().expect("final usage event");
        assert!(final_event["choices"].as_array().unwrap().is_empty());
        let usage = &final_event["usage"];
        for event in &events[..events.len() - 1] {
            let snapshot = &event["usage"];
            if continuous {
                assert_eq!(snapshot["prompt_tokens"], 10 - unbilled, "{event}");
                assert_eq!(
                    snapshot["prompt_tokens_details"]["cached_tokens"],
                    10 - unbilled
                );
                assert_eq!(
                    snapshot["total_tokens"].as_u64().unwrap(),
                    u64::from(10 - unbilled) + snapshot["completion_tokens"].as_u64().unwrap()
                );
                if !event["choices"][0]["finish_reason"].is_null() {
                    assert_eq!(snapshot, usage, "finish and final usage must agree");
                }
            } else {
                assert!(snapshot.is_null(), "{event}");
            }
        }
        assert!(events
            .iter()
            .any(|event| event["choices"][0]["delta"]["content"] == "hi"));
        assert!(events
            .iter()
            .any(|event| event["choices"][0]["finish_reason"] == "stop"));
        assert_eq!(usage["prompt_tokens"], 10 - unbilled);
        assert_eq!(
            usage["total_tokens"],
            usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap()
        );
    }
}

/// The engine on this path does not count reasoning tokens; the gateway's
/// reasoning parser does, and reports them whenever it ran (zero included),
/// as an engine with a reasoning parser does.
#[tokio::test]
async fn chat_usage_counts_the_tokens_the_reasoning_parser_split_off() {
    for (texts, reasoning, expected) in [
        (vec!["<think>", "ab", "</think>", "de"], "ab", 2),
        // Both delimiters in the reasoning chunk, alone and with content:
        // they are not reasoning tokens.
        (vec!["<think>ab</think>", "de"], "ab", 2),
        (vec!["<think>ab</think>de"], "ab", 2),
        (vec!["hi"], "", 0),
    ] {
        let mut responses: Vec<_> = texts.iter().map(|text| chunk(0, text)).collect();
        responses.push(complete(0, "stop"));
        let (stream, server) = scripted_stream(responses, "0").await;
        let (tx, rx) = sse_channel();
        let request = serde_json::json!({
            "model": "eof-test", "messages": [], "stream": true,
            "separate_reasoning": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true}
        });
        let spec = chat_with_format(
            &serde_json::from_value(request).unwrap(),
            None,
            Some("qwen3"),
            "",
            false,
        );
        let result = processor()
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(chat_text(&events, 0, "reasoning_content"), reasoning);
        let usage = &events.last().expect("final usage event")["usage"];
        assert_eq!(
            usage["completion_tokens_details"]["reasoning_tokens"], expected,
            "{usage}"
        );
        // The continuous usage never counts fewer reasoning tokens than the
        // chunk before it: the content chunk after a crossed delimiter agrees
        // with the reasoning chunk of its frame.
        let mut last = 0;
        for event in &events {
            if let Some(count) =
                event["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64()
            {
                assert!(count >= last, "reasoning count fell from {last}: {event}");
                last = count;
            }
        }
    }
}

#[tokio::test]
async fn messages_eof_emits_thinking_tail_before_block_stop() {
    for send_complete in [true, false] {
        let mut responses = vec![chunk(0, "<think>first"), chunk(0, "</thi")];
        if send_complete {
            responses.push(complete(0, "length"));
        }
        let (stream, server) = scripted_stream(responses, "0").await;
        let (tx, rx) = sse_channel();
        let spec = messages_spec(true);
        let result = processor()
            .process_messages_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        let thinking: String = events
            .iter()
            .filter_map(|event| event["delta"]["thinking"].as_str())
            .collect();
        assert_eq!(thinking, "first</thi");
        let types: Vec<_> = events
            .iter()
            .filter_map(|event| event["type"].as_str())
            .collect();
        // The tail, then the block's signature, then the stop.
        assert_eq!(
            types,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(events[1]["content_block"]["type"], "thinking");
        assert_eq!(events[4]["delta"]["type"], "signature_delta");
        // The engine's `length` after 17 tokens of a 4096-token budget is the
        // window's; an EOF without a Complete ends the turn.
        assert_eq!(
            events[6]["delta"]["stop_reason"],
            if send_complete {
                "model_context_window_exceeded"
            } else {
                "end_turn"
            }
        );
    }
}

/// A Messages stream the engine stops on its own stop token (the matched id
/// of the EOS) ends the turn, as the whole message does; one a stop sequence
/// of the request's stops (the matched string) is `stop_sequence`, naming it.
#[tokio::test]
async fn messages_stream_stop_reason_follows_what_the_engine_matched() {
    use smg_grpc_client::vllm_engine::proto::generate_complete::MatchedStop;

    for (matched, stop_reason, stop_sequence) in [
        (None, "end_turn", Value::Null),
        (
            Some(MatchedStop::MatchedTokenId(7)),
            "end_turn",
            Value::Null,
        ),
        (
            Some(MatchedStop::MatchedStopStr("###".to_string())),
            "stop_sequence",
            serde_json::json!("###"),
        ),
    ] {
        let mut done = complete(0, "stop");
        if let Some(GenerationEvent::Complete(complete)) = done.response.as_mut() {
            complete.matched_stop = matched.clone();
        }
        let (stream, server) = scripted_stream(vec![chunk(0, "Hi."), done], "0").await;
        let (tx, rx) = sse_channel();
        let spec = MessagesResponseSpec {
            prompt_tokens: 0,
            max_tokens: 4096,
            context_window: None,
            thinking_requested: false,
            thinking_text_returned: true,
            has_tools: false,
            chat_tools: Vec::new().into(),
            stop_sequences: Some(StringOrArray::Array(vec!["###".to_string()])),
            symphony: Assignment::plain(),
            stop_rest: None,
            first_tool_call_only: false,
        };
        let result = processor()
            .process_messages_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        let delta = events
            .iter()
            .find(|event| event["type"] == "message_delta")
            .expect("message_delta");
        assert_eq!(delta["delta"]["stop_reason"], stop_reason, "{matched:?}");
        assert_eq!(
            delta["delta"]["stop_sequence"], stop_sequence,
            "{matched:?}"
        );
    }
}

/// A Messages response to `text` through the `qwen3_tagged` tool parser, which
/// reports a call's name before its arguments: the type of each content block
/// and the stop reason.
async fn qwen3_tagged_messages(text: &str, finish: &str, stream: bool) -> (Vec<String>, String) {
    let request = serde_json::from_value::<messages::CreateMessageRequest>(serde_json::json!({
        "model": "eof-test", "max_tokens": 16,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}]
    }))
    .expect("messages request");
    let spec = messages_with_format(&request, Some("qwen3_tagged"), None, "");
    let mut last = complete(0, finish);
    if let Some(GenerationEvent::Complete(complete)) = &mut last.response {
        complete.output_ids = text.chars().map(u32::from).collect();
        // The engine's count is the output's: a `length` finish past the
        // request's budget of 16 is the budget's, not the window's.
        complete.completion_tokens = complete.output_ids.len() as u32;
    }
    let (grpc_stream, server) = scripted_stream(vec![chunk(0, text), last], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let read = if stream {
        let processor = StreamingProcessor::new("vllm");
        let (tx, rx) = sse_channel();
        let result = processor
            .process_messages_streaming_chunks(
                grpc_stream,
                dispatch(),
                tokenizer,
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        assert!(result.is_ok(), "{result:?}");
        let events = collect_events(rx).await;
        let blocks = events
            .iter()
            .filter(|event| event["type"] == "content_block_start")
            .map(|event| event["content_block"]["type"].as_str().unwrap().to_string())
            .collect();
        let delta = events.iter().find(|event| event["type"] == "message_delta");
        let stop_reason = &delta.unwrap()["delta"]["stop_reason"];
        (blocks, stop_reason.as_str().unwrap().to_string())
    } else {
        let processor = ResponseProcessor::new();
        let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
        let (message, _) = processor
            .process_non_streaming_messages_response(
                context::ExecutionResult::Single {
                    stream: grpc_stream,
                    dispatch_start: Instant::now(),
                },
                spec,
                dispatch(),
                &mut decoder,
            )
            .await
            .unwrap_or_else(|response| panic!("{}", response.status()));
        let message = serde_json::to_value(message).unwrap();
        let blocks = message["content"].as_array().unwrap().iter();
        let blocks = blocks
            .map(|block| block["type"].as_str().unwrap().to_string())
            .collect();
        (blocks, message["stop_reason"].as_str().unwrap().to_string())
    };
    server.abort();
    read
}

#[tokio::test]
async fn messages_truncated_after_a_tool_call_starts_stop_at_max_tokens() {
    // The output ends inside a call the parser already named, or after a
    // whole call. Only an output that finished calls a tool.
    let cut = "<tool_call>\n<function=lookup>\n<parameter=city>\nPar";
    let whole = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>\nThen";
    for (text, stream) in [(cut, true), (whole, true), (whole, false)] {
        for (finish, stop_reason) in [("length", "max_tokens"), ("stop", "tool_use")] {
            let (blocks, got) = qwen3_tagged_messages(text, finish, stream).await;
            assert!(
                blocks.iter().any(|block| block == "tool_use"),
                "{text:?} {finish} stream={stream}: {blocks:?}"
            );
            assert_eq!(got, stop_reason, "{text:?} {finish} stream={stream}");
        }
    }
}

#[tokio::test]
async fn deepseek_usage_rides_on_the_last_finish_chunk() {
    for options in [
        serde_json::json!(null),
        serde_json::json!({"include_usage": false}),
        serde_json::json!({"include_usage": true}),
        serde_json::json!({"include_usage": true, "continuous_usage_stats": true}),
    ] {
        for (choices, unbilled) in [(1, 0), (2, 3)] {
            let mut frames = Vec::new();
            for index in 0..choices {
                frames.push(chunk(index, "<think>reason</think>answer<thi"));
                let mut final_frame = complete_with_prompt(index, "length", 10);
                if let Some(GenerationEvent::Complete(complete)) = &mut final_frame.response {
                    complete.cached_tokens = 8;
                    complete.completion_tokens = 31;
                }
                frames.push(final_frame);
            }
            let (stream, server) = scripted_stream(frames, "0").await;
            let (tx, rx) = sse_channel();
            let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "deepseek-flash", "messages": [], "stream": true, "n": choices,
                "stream_options": options, "separate_reasoning": true
            }))
            .unwrap();
            let mut spec = chat_with_format(&req, None, Some("qwen3"), "", false);
            spec.unbilled_prompt_tokens = unbilled;
            let result = processor()
                .process_streaming_chunks(
                    stream,
                    dispatch(),
                    Arc::new(CharacterTokenizer::default()),
                    (None, None, false, false, false),
                    spec,
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            let events = collect_events(rx).await;
            server.abort();
            assert!(result.is_ok(), "{result:?}");
            assert!(events.len() > 2, "{events:?}");
            assert!(
                events
                    .iter()
                    .all(|event| event["choices"].as_array().unwrap().len() == 1),
                "no usage-only chunk: {events:?}"
            );
            let last = events.last().unwrap();
            assert_eq!(last["choices"][0]["finish_reason"], "length");
            assert!(last["choices"][0]["delta"]["content"].is_null());
            assert_eq!(last["usage"]["prompt_tokens"], 10 - unbilled);
            assert_eq!(last["usage"]["completion_tokens"], 31 * choices);
            assert_eq!(last["usage"]["total_tokens"], 10 - unbilled + 31 * choices);
            assert_eq!(
                last["usage"]["prompt_tokens_details"]["cached_tokens"],
                8.min(10 - unbilled)
            );
            // The six tokens of `reason` per choice, split out of the one
            // chunk by the gateway's reasoning parser.
            assert_eq!(
                last["usage"]["completion_tokens_details"]["reasoning_tokens"],
                6 * choices
            );
            for event in &events[..events.len() - 1] {
                if options["include_usage"] == true {
                    assert_eq!(event.get("usage"), Some(&Value::Null), "{event}");
                } else {
                    assert!(event.get("usage").is_none(), "{event}");
                }
            }
            for index in 0..choices {
                assert_eq!(chat_text(&events, index, "content"), "answer<thi");
                assert_eq!(chat_text(&events, index, "reasoning_content"), "reason");
            }
        }
    }
}

#[tokio::test]
async fn deepseek_does_not_emit_aggregate_usage_without_complete_frames() {
    for (status, partial) in [("0", false), ("13", false), ("0", true)] {
        let mut frames = vec![chunk(0, "hello")];
        if partial {
            frames.extend([complete(0, "stop"), chunk(1, "unfinished")]);
        }
        let (stream, server) = scripted_stream(frames, status).await;
        let (tx, rx) = sse_channel();
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "deepseek-flash", "messages": [], "stream": true, "n": if partial {2} else {1},
            "stream_options": {"include_usage": true}
        }))
        .unwrap();
        let result = processor()
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                ChatResponseSpec::from(&req),
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert_eq!(result.is_ok(), status == "0");
        assert!(!events.is_empty());
        assert!(
            events
                .iter()
                .all(|event| event.get("usage") == Some(&Value::Null)),
            "{events:?}"
        );
    }
}

/// The content block starts and stops from `messages_blocks_and_inputs`.
async fn messages_blocks(
    format: &str,
    tool_choice: Option<messages::ToolChoice>,
    texts: &[&str],
    schema_after: Option<&str>,
) -> Vec<String> {
    messages_blocks_and_inputs(format, tool_choice, texts, schema_after)
        .await
        .0
}

/// The content block starts and stops of a Messages stream of `texts`, and
/// the input of each `tool_use` block joined from its `input_json_delta`s as
/// a client SDK builds it (the joined text if it is not complete JSON). A
/// block starts only when none is open, and every delta goes to the open
/// block and matches its type.
async fn messages_blocks_and_inputs(
    format: &str,
    tool_choice: Option<messages::ToolChoice>,
    texts: &[&str],
    schema_after: Option<&str>,
) -> (Vec<String>, Vec<Value>) {
    let mut body = serde_json::json!({
        "model":"eof-test","messages":[],"max_tokens":4096,
        "thinking":{"type":"enabled","budget_tokens":1024},
        "tools":[{"name":"lookup","input_schema":{"type":"object","properties":{}}}]
    });
    if let Some(choice) = tool_choice {
        body["tool_choice"] = serde_json::to_value(choice).unwrap();
    }
    let request = serde_json::from_value(body).expect("messages request");
    let mut spec = MessagesResponseSpec::from(&request);
    spec.symphony = output_assignment(
        Asks::for_messages(&request, false),
        Some(format),
        None,
        schema_after.unwrap_or_default(),
        schema_after.is_some(),
    );
    let processor = StreamingProcessor::new("vllm");
    let mut frames: Vec<_> = texts.iter().map(|text| chunk(0, text)).collect();
    frames.push(complete(0, "stop"));
    let (stream, server) = scripted_stream(frames, "0").await;
    let (tx, rx) = sse_channel();
    let result = processor
        .process_messages_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            (None, None, false, false, false),
            spec,
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    let mut open = None;
    let mut blocks = Vec::new();
    let mut inputs = Vec::new();
    for event in &events {
        let index = &event["index"];
        match event["type"].as_str() {
            Some("content_block_start") => {
                let kind = event["content_block"]["type"].as_str().unwrap_or_default();
                blocks.push(format!("start {index} {kind:?}"));
                assert!(open.replace((index, kind)).is_none(), "{blocks:?}");
                if kind == "tool_use" {
                    inputs.push(String::new());
                }
            }
            Some("content_block_delta") => {
                let delta = &event["delta"];
                let kind = match delta["type"].as_str() {
                    Some("text_delta") => "text",
                    Some("input_json_delta") => "tool_use",
                    Some("thinking_delta" | "signature_delta") => "thinking",
                    other => panic!("unexpected delta {other:?}"),
                };
                assert_eq!(open, Some((index, kind)), "delta {delta} after {blocks:?}");
                if let Some(json) = delta["partial_json"].as_str() {
                    inputs.last_mut().expect("open tool_use").push_str(json);
                }
            }
            Some("content_block_stop") => {
                blocks.push(format!("stop {index}"));
                assert_eq!(open.take().map(|open| open.0), Some(index), "{blocks:?}");
            }
            _ => {}
        }
    }
    let inputs = inputs
        .iter()
        .map(|json| match json.as_str() {
            "" => serde_json::json!({}),
            json => serde_json::from_str(json).unwrap_or_else(|_| json.into()),
        })
        .collect();
    (blocks, inputs)
}

fn delta_tool_calls(events: &[Value]) -> Vec<&Value> {
    events
        .iter()
        .flat_map(|event| {
            event["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
        })
        .collect()
}

/// A streamed function call has one start and any number of argument deltas.
fn assert_lookup_argument(events: &[Value], input: Value) {
    let calls = delta_tool_calls(events);
    assert!(!calls.is_empty(), "{events:?}");
    assert!(calls.iter().all(|call| call["index"] == 0));
    let starts: Vec<_> = calls
        .iter()
        .filter(|call| call["function"]["name"].is_string())
        .collect();
    assert_eq!(starts.len(), 1, "{events:?}");
    assert_eq!(starts[0]["function"]["name"], "lookup");
    assert!(starts[0]["id"].as_str().is_some_and(|id| !id.is_empty()));
    let arguments: String = calls
        .iter()
        .filter_map(|call| call["function"]["arguments"].as_str())
        .collect();
    assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), input);
}

/// Streams `output` through the qwen tool and reasoning parsers with the
/// reasoning already in the prefill, for a chat request that offers the
/// `lookup` tool under `tool_choice`: the SSE events of the stream, which
/// must end without an error.
async fn prefilled_reasoning_tool_events(tool_choice: Value, output: &str) -> Vec<Value> {
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model":"test-model", "messages":[], "separate_reasoning":true,
        "tool_choice":tool_choice,
        "tools":[{"type":"function","function":{"name":"lookup",
            "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
    }))
    .unwrap();
    let forced = matches!(&request.tool_choice, Some(choice) if choice.forces_call());
    let spec = chat_with_format(&request, Some("qwen3_tagged"), None, "<think>", forced);
    let mut frames: Vec<_> = output.chars().map(|ch| chunk(0, &ch.to_string())).collect();
    frames.push(complete(0, "stop"));
    let (stream, server) = scripted_stream(frames, "0").await;
    let (tx, rx) = sse_channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "fixture collector is joined before assertions"
    )]
    let collector = tokio::spawn(collect_events(rx));
    let result = StreamingProcessor::new("vllm")
        .process_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            (None, None, false, false, false),
            spec,
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collector.await.unwrap();
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    events
}

#[tokio::test]
async fn vllm_native_auto_tool_stream_keeps_prefilled_reasoning() {
    let output = "plan</think>\n<tool_call>\n<function=lookup>\n<parameter=q>\nParis\n</parameter>\n</function>\n</tool_call>";
    let events = prefilled_reasoning_tool_events(serde_json::json!("auto"), output).await;
    assert_eq!(chat_text(&events, 0, "reasoning_content"), "plan");
    assert_eq!(chat_text(&events, 0, "content").trim(), "");
    let calls = delta_tool_calls(&events);
    assert!(calls
        .iter()
        .any(|call| call["function"]["name"] == "lookup"));
    let args: String = calls
        .iter()
        .filter_map(|call| call["function"]["arguments"].as_str())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        serde_json::json!({"q":"Paris"})
    );
}

#[tokio::test]
async fn vllm_json_tool_stream_keeps_prefilled_reasoning() {
    for (tool_choice, output) in [
        (
            serde_json::json!("required"),
            r#"plan</think>[{"name":"lookup","parameters":{"q":"Paris"}}]"#,
        ),
        (
            serde_json::json!({"type":"function", "function":{"name":"lookup"}}),
            r#"plan</think>{"q":"Paris"}"#,
        ),
    ] {
        let events = prefilled_reasoning_tool_events(tool_choice, output).await;
        assert_eq!(chat_text(&events, 0, "reasoning_content"), "plan");
        assert_eq!(chat_text(&events, 0, "content"), "");
        let calls = delta_tool_calls(&events);
        assert!(calls
            .iter()
            .any(|call| call["function"]["name"] == "lookup"));
        let args: String = calls
            .iter()
            .filter_map(|call| call["function"]["arguments"].as_str())
            .collect();
        assert_eq!(
            serde_json::from_str::<Value>(&args).unwrap(),
            serde_json::json!({"q":"Paris"})
        );
        assert!(events
            .iter()
            .any(|event| event["choices"][0]["finish_reason"] == "tool_calls"));
    }
}

fn gemma4_prompt_outputs() -> [(&'static str, &'static str, &'static str, &'static str); 3] {
    [
        ("<|im_start|>model\n", "answer", "", "answer"),
        (
            "<|im_start|>model\n",
            "<|channel>thought\nplan<channel|>answer",
            "plan",
            "answer",
        ),
        (
            "<|im_start|>model<|channel>thought\n",
            r#"plan<|tool_call>call:lookup{q:<|"|>Paris<|"|>}<tool_call|>"#,
            "plan",
            "",
        ),
    ]
}

fn gemma4_frames(output: &str, streaming: bool) -> Vec<proto::GenerateResponse> {
    let mut final_frame = complete(0, "stop");
    if let Some(GenerationEvent::Complete(complete)) = &mut final_frame.response {
        complete.output_ids = output.chars().map(u32::from).collect();
    }
    let mut frames: Vec<_> = if streaming {
        output.chars().map(|ch| chunk(0, &ch.to_string())).collect()
    } else {
        Vec::new()
    };
    frames.push(final_frame);
    frames
}

#[tokio::test]
async fn gemma4_rendered_prompt_state_controls_chat_responses() {
    let model = "google/gemma-4-serve";
    for configured in [Some("gemma4"), None] {
        for (prompt, output, reasoning, content) in gemma4_prompt_outputs() {
            for streaming in [false, true] {
                let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                    "model":model, "messages":[], "separate_reasoning":true,
                    "chat_template_kwargs":{"enable_thinking":true},
                    "tools":[{"type":"function","function":{"name":"lookup",
                        "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
                }))
                .unwrap();
                let spec = chat_with_format(&request, Some("gemma4"), configured, prompt, false);
                let (stream, server) = scripted_stream(gemma4_frames(output, streaming), "0").await;
                let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
                let mut metadata = dispatch();
                metadata.model = model.to_string();
                if streaming {
                    let (tx, rx) = sse_channel();
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "fixture collector is joined before assertions"
                    )]
                    let collector = tokio::spawn(collect_events(rx));
                    let result = StreamingProcessor::new("vllm")
                        .process_streaming_chunks(
                            stream,
                            metadata,
                            tokenizer,
                            (None, None, false, false, false),
                            spec,
                            &tx,
                            None,
                        )
                        .await;
                    drop(tx);
                    let events = collector.await.unwrap();
                    server.abort();
                    assert!(result.is_ok(), "{result:?}");
                    assert_eq!(chat_text(&events, 0, "reasoning_content"), reasoning);
                    assert_eq!(chat_text(&events, 0, "content"), content);
                    if content.is_empty() {
                        assert_lookup_argument(&events, serde_json::json!({"q":"Paris"}));
                    } else {
                        assert!(delta_tool_calls(&events).is_empty());
                    }
                } else {
                    let mut decoder =
                        utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
                    let (response, _) = ResponseProcessor::new()
                        .process_non_streaming_chat_response(
                            context::ExecutionResult::Single {
                                stream,
                                dispatch_start: Instant::now(),
                            },
                            spec,
                            metadata,
                            tokenizer,
                            &mut decoder,
                            false,
                        )
                        .await
                        .unwrap_or_else(|error| panic!("{}", error.status()));
                    server.abort();
                    let message = &response.choices[0].message;
                    assert_eq!(
                        message.reasoning_content.as_deref().unwrap_or_default(),
                        reasoning
                    );
                    assert_eq!(message.content.as_deref().unwrap_or_default(), content);
                    assert_eq!(message.tool_calls.is_some(), content.is_empty());
                    if let Some(calls) = &message.tool_calls {
                        assert_eq!(calls.len(), 1);
                        assert_eq!(calls[0].function.name, "lookup");
                        assert_eq!(
                            serde_json::from_str::<Value>(
                                calls[0].function.arguments.as_deref().unwrap()
                            )
                            .unwrap(),
                            serde_json::json!({"q":"Paris"})
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn gemma4_rendered_prompt_state_controls_messages_responses() {
    let model = "google/gemma-4-serve";
    for configured in [Some("gemma4"), None] {
        for (prompt, output, reasoning, content) in gemma4_prompt_outputs() {
            for streaming in [false, true] {
                let request: messages::CreateMessageRequest = serde_json::from_value(serde_json::json!({
                    "model":model, "max_tokens":64, "messages":[],
                    "thinking":{"type":"enabled", "budget_tokens":1024},
                    "tools":[{"name":"lookup", "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]
                })).unwrap();
                let spec = messages_with_format(&request, Some("gemma4"), configured, prompt);
                let mut metadata = dispatch();
                metadata.model = model.to_string();
                let answer = messages_answer(
                    gemma4_frames(output, streaming),
                    spec,
                    metadata,
                    Arc::new(CharacterTokenizer::default()),
                    streaming,
                )
                .await;
                let (thinking, text) = thinking_and_text(&answer, streaming);
                assert_eq!(thinking, reasoning);
                assert_eq!(text, content);
                if streaming {
                    let calls: Vec<_> = answer
                        .iter()
                        .filter(|event| {
                            event["type"] == "content_block_start"
                                && event["content_block"]["type"] == "tool_use"
                        })
                        .collect();
                    assert_eq!(calls.len(), usize::from(content.is_empty()), "{answer:?}");
                    if let Some(call) = calls.first() {
                        assert_eq!(call["content_block"]["name"], "lookup");
                        let arguments: String = answer
                            .iter()
                            .filter_map(|event| event["delta"]["partial_json"].as_str())
                            .collect();
                        assert_eq!(
                            serde_json::from_str::<Value>(&arguments).unwrap(),
                            serde_json::json!({"q":"Paris"})
                        );
                    }
                } else {
                    let calls: Vec<_> = answer
                        .iter()
                        .filter(|block| block["type"] == "tool_use")
                        .collect();
                    assert_eq!(calls.len(), usize::from(content.is_empty()), "{answer:?}");
                    if let Some(call) = calls.first() {
                        assert_eq!(call["name"], "lookup");
                        assert_eq!(call["input"], serde_json::json!({"q":"Paris"}));
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn gemma4_stream_native_tool_choices_preserve_reasoning_and_arguments() {
    let output = r#"<|channel>thought
plan<|tool_call>call:lookup{q:<|"|>Paris<|"|>}<tool_call|>"#;
    for tool_choice in [
        serde_json::json!("auto"),
        serde_json::json!("required"),
        serde_json::json!({"type":"function", "function":{"name":"lookup"}}),
    ] {
        let request = serde_json::from_value(serde_json::json!({
            "model":"eof-test", "messages":[], "separate_reasoning":true,
            "tool_choice":tool_choice, "tools":[{"type":"function","function":{"name":"lookup",
                "parameters":{"type":"object","properties":{}}}}]
        }))
        .unwrap();
        let spec = chat_with_format(&request, Some("gemma4"), Some("gemma4"), "", false);
        let mut frames: Vec<_> = output.chars().map(|ch| chunk(0, &ch.to_string())).collect();
        frames.push(complete(0, "stop"));
        let (stream, server) = scripted_stream(frames, "0").await;
        let (tx, rx) = sse_channel();
        let result = StreamingProcessor::new("vllm")
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(chat_text(&events, 0, "reasoning_content"), "plan");
        assert_eq!(chat_text(&events, 0, "content"), "");
        assert_lookup_argument(&events, serde_json::json!({"q":"Paris"}));
        assert!(events
            .iter()
            .any(|event| event["choices"][0]["finish_reason"] == "tool_calls"));
    }
}

#[tokio::test]
async fn gemma4_messages_stream_native_required_and_named_keep_block_order() {
    for choice in [
        messages::ToolChoice::Any {
            disable_parallel_tool_use: None,
        },
        messages::ToolChoice::Tool {
            name: "lookup".to_string(),
            disable_parallel_tool_use: None,
        },
    ] {
        let (blocks, inputs) = messages_blocks_and_inputs(
            "gemma4",
            Some(choice),
            &[
                "<|channel>thought\nplan",
                r#"<|tool_call>call:lookup{q:<|"|>Paris<|"|>}<tool_call|>"#,
            ],
            None,
        )
        .await;
        assert_eq!(
            blocks,
            [
                "start 0 \"thinking\"",
                "stop 0",
                "start 1 \"tool_use\"",
                "stop 1",
            ]
        );
        assert_eq!(inputs, [serde_json::json!({"q":"Paris"})]);
    }
}

#[tokio::test]
async fn gemma4_messages_nonstream_native_required_and_named_keep_arguments() {
    let output = r#"<|channel>thought
plan<|tool_call>call:lookup{q:<|"|>Paris<|"|>}<tool_call|>"#;
    for tool_choice in [
        serde_json::json!({"type":"any"}),
        serde_json::json!({"type":"tool","name":"lookup"}),
    ] {
        let request: messages::CreateMessageRequest = serde_json::from_value(serde_json::json!({
            "model":"eof-test", "max_tokens":64,
            "messages":[{"role":"user","content":"weather?"}],
            "thinking":{"type":"enabled", "budget_tokens":1024}, "tool_choice":tool_choice,
            "tools":[{"name":"lookup", "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]
        })).unwrap();
        let mut final_frame = complete(0, "stop");
        if let Some(GenerationEvent::Complete(complete)) = &mut final_frame.response {
            complete.output_ids = output.chars().map(u32::from).collect();
        }
        let (stream, server) = scripted_stream(vec![final_frame], "0").await;
        let processor = ResponseProcessor::new();
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
        let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
        let result = processor
            .process_non_streaming_messages_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                messages_with_format(&request, Some("gemma4"), Some("gemma4"), ""),
                dispatch(),
                &mut decoder,
            )
            .await
            .map(|(message, _)| message);
        server.abort();
        let response =
            serde_json::to_value(result.unwrap_or_else(|error| panic!("{}", error.status())))
                .unwrap();
        assert_eq!(response["stop_reason"], "tool_use");
        assert_eq!(response["content"].as_array().unwrap().len(), 2);
        assert_eq!(response["content"][0]["type"], "thinking");
        assert_eq!(response["content"][0]["thinking"], "plan");
        assert_eq!(response["content"][1]["type"], "tool_use");
        assert_eq!(response["content"][1]["name"], "lookup");
        assert_eq!(
            response["content"][1]["input"],
            serde_json::json!({"q":"Paris"})
        );
    }
}

#[tokio::test]
async fn messages_blocks_do_not_overlap_with_deepseek_parsers() {
    // `</think>` ends reasoning without text, and the arguments of a specific
    // tool follow in the next chunk.
    let tool = messages::ToolChoice::Tool {
        name: "lookup".to_string(),
        disable_parallel_tool_use: None,
    };
    assert_eq!(
        messages_blocks(
            "deepseek_v3",
            Some(tool),
            &["plan", "</think>", "{}"],
            Some("<think>"),
        )
        .await,
        [
            "start 0 \"thinking\"",
            "stop 0",
            "start 1 \"tool_use\"",
            "stop 1",
        ]
    );
    // A reasoning parser that enters reasoning again after text.
    assert_eq!(
        messages_blocks(
            "deepseek_v4.1",
            None,
            &[
                "<think>plan",
                "</think>",
                "answer",
                "<think>",
                "more",
                "</think>",
                "done"
            ],
            None,
        )
        .await,
        [
            "start 0 \"thinking\"",
            "stop 0",
            "start 1 \"text\"",
            "stop 1",
            "start 2 \"thinking\"",
            "stop 2",
            "start 3 \"text\"",
            "stop 3",
        ]
    );
    // A brace between two thoughts is literal content. It keeps its place
    // before the second thinking block, even when the following chunk opens it.
    assert_eq!(
        messages_blocks(
            "deepseek_v4.1",
            None,
            &["<think>plan", "</think>", "{", "<think>", "more"],
            None,
        )
        .await,
        [
            "start 0 \"thinking\"",
            "stop 0",
            "start 1 \"text\"",
            "stop 1",
            "start 2 \"thinking\"",
            "stop 2",
        ]
    );
}

#[tokio::test]
async fn messages_tool_arguments_precede_text_in_the_same_chunk() {
    // With multi-token chunks, qwen3_tagged returns the arguments that finish a
    // call together with the text after the call.
    let (blocks, inputs) = messages_blocks_and_inputs(
        "qwen3_tagged",
        None,
        &[
            "<tool_call>\n<function=lookup>\n<parameter=q>\n1",
            "\n</parameter>\n</function>\n</tool_call>Done.\n<tool_call>\n<function=lookup>\n",
            "<parameter=q>\n2\n</parameter>\n</function>\n</tool_call>",
        ],
        None,
    )
    .await;
    assert_eq!(
        blocks,
        [
            "start 0 \"tool_use\"",
            "stop 0",
            "start 1 \"text\"",
            "stop 1",
            "start 2 \"tool_use\"",
            "stop 2",
        ]
    );
    assert_eq!(
        inputs,
        [serde_json::json!({"q": 1}), serde_json::json!({"q": 2})]
    );
    for (texts, input) in [
        (
            [
                "<tool_call>\n<function=lookup>\n<parameter=q>\nPar",
                "is\n</parameter>\n</function>\n</tool_call>\nDone.",
            ],
            serde_json::json!({"q": "Paris"}),
        ),
        (
            [
                "<tool_call>\n<function=lookup>\n<parameter=a>\nx\n</parameter>\n",
                "<parameter=b>\ny\n</parameter>\n</function>\n</tool_call>\nDone.",
            ],
            serde_json::json!({"a": "x", "b": "y"}),
        ),
    ] {
        let (blocks, inputs) = messages_blocks_and_inputs("qwen3_tagged", None, &texts, None).await;
        assert_eq!(
            blocks,
            [
                "start 0 \"tool_use\"",
                "stop 0",
                "start 1 \"text\"",
                "stop 1"
            ]
        );
        assert_eq!(inputs, [input]);
    }
}

#[tokio::test]
async fn messages_keep_reasoning_and_function_arguments_in_separate_blocks() {
    let tool = messages::ToolChoice::Tool {
        name: "lookup".to_string(),
        disable_parallel_tool_use: None,
    };
    let (blocks, inputs) = messages_blocks_and_inputs(
        "qwen3",
        Some(tool),
        &["<thi", "nk>plan", "</think>", "{}"],
        Some(""),
    )
    .await;
    assert_eq!(
        blocks,
        [
            "start 0 \"thinking\"",
            "stop 0",
            "start 1 \"tool_use\"",
            "stop 1"
        ]
    );
    assert_eq!(inputs, [serde_json::json!({})]);

    // A thinking marker inside a tool parameter belongs to the argument.
    // Splitting the marker across chunks leaves the open tool block intact.
    for (texts, input) in [
        (
            [
                "<tool_call>\n<function=lookup>\n<parameter=q>\nA ",
                "<think>x</think> B\n</parameter>\n",
                "</function>\n</tool_call>",
            ],
            serde_json::json!({"q": "A <think>x</think> B"}),
        ),
        (
            [
                "<tool_call>\n<function=lookup>\n<parameter=q>\nA\n</parameter>\n",
                "<parameter=r>\nB <thi",
                "nk>x\n</parameter>\n</function>\n</tool_call>",
            ],
            serde_json::json!({"q":"A", "r":"B <think>x"}),
        ),
    ] {
        let (blocks, inputs) = messages_blocks_and_inputs("qwen3_tagged", None, &texts, None).await;
        assert_eq!(blocks, ["start 0 \"tool_use\"", "stop 0"]);
        assert_eq!(inputs, [input]);
    }
}

// ── A stream the engine ends before completion ─────────────────────────────

/// A stream the engine ends with `status` after `responses`: what a worker
/// that goes away mid-stream looks like from the gateway's side.
async fn cut_stream(
    responses: Vec<proto::GenerateResponse>,
    status: tonic::Status,
) -> (ProtoStream, JoinHandle<()>) {
    let frames: Vec<Result<Frame<Bytes>, tonic::Status>> = responses
        .iter()
        .map(|response| Ok(data_frame(response)))
        .chain(std::iter::once(Err(status)))
        .collect();
    let (client, server) = mock_client().await;
    let stream = response_stream(stream::iter(frames), client);
    (stream, server)
}

/// What a connection to the engine that breaks mid-stream surfaces as.
fn connection_lost() -> tonic::Status {
    tonic::Status::internal("h2 protocol error: error reading a body from connection")
}

#[tokio::test]
async fn messages_stream_cut_keeps_upstream_failure_and_does_not_finish_decoding() {
    let (stream, server) = cut_stream(vec![chunk(0, "Hel")], connection_lost()).await;
    let (tx, rx) = sse_channel();
    let result = processor()
        .process_messages_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            (None, None, false, false, false),
            messages_spec(false),
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();

    match result {
        Err(utils::StreamFailure::Upstream {
            status,
            completion_tokens,
            ..
        }) => {
            assert_eq!(status.code(), tonic::Code::Internal);
            assert_eq!(completion_tokens, 3);
        }
        other => panic!("an upstream failure, not {other:?}"),
    }
    assert!(events.iter().all(|event| event["type"] != "message_stop"));
}

/// A worker whose breaker opens on the first failure.
fn breaker_worker() -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("http://engine-under-test:8000")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

#[tokio::test]
async fn chat_stream_cut_by_the_engine_is_an_upstream_failure_with_the_tokens_so_far() {
    let (stream, server) = cut_stream(vec![chunk(0, "Hel")], connection_lost()).await;
    let (tx, rx) = sse_channel();
    let result = processor()
        .process_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            (None, None, false, false, false),
            chat_spec(false),
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();

    match result {
        Err(utils::StreamFailure::Upstream {
            status,
            completion_tokens,
            ..
        }) => {
            assert_eq!(
                status.message(),
                "h2 protocol error: error reading a body from connection"
            );
            assert_eq!(completion_tokens, 3, "the tokens delivered before the cut");
        }
        other => panic!("an upstream failure, not {other:?}"),
    }
    // What the engine produced before the failure went out.
    assert_eq!(chat_text(&events, 0, "content"), "Hel");
}

/// A chat stream of one chunk that the engine ends with `status`, through
/// `process_streaming_response`: the SSE frames the client read, and the
/// worker the stream was read from (its breaker opens on the first failure).
async fn frames_of_a_chat_stream_cut_with(status: tonic::Status) -> (Vec<String>, Arc<dyn Worker>) {
    let (stream, server) = cut_stream(vec![chunk(0, "Hi")], status).await;
    let worker = breaker_worker();
    let selection = context::WorkerSelection::Single {
        worker: Arc::clone(&worker).into(),
    };
    let source =
        utils::StreamSource::new(Some(&selection), &dispatch(), metrics_labels::ENDPOINT_CHAT);
    let response = Arc::new(processor())
        .process_streaming_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            chat_spec(false),
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            false,
            None,
            None,
            source,
        )
        .await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "the headers were out before the cut"
    );
    let body = http_body_util::BodyExt::collect(response.into_body())
        .await
        .expect("the SSE body")
        .to_bytes();
    let text = std::str::from_utf8(&body).expect("UTF-8 SSE");
    server.abort();
    let frames = text
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(str::to_string)
        .collect();
    (frames, worker)
}

/// The error event that ends a cut stream, which `[DONE]` follows.
fn error_event_before_done(frames: &[String]) -> Value {
    let [.., error, done] = frames else {
        panic!("an error event and [DONE]: {frames:?}");
    };
    assert_eq!(done, "data: [DONE]");
    serde_json::from_str(error.strip_prefix("data: ").expect("a data line"))
        .expect("the error event is JSON")
}

#[tokio::test]
async fn chat_stream_cut_by_the_engine_ends_with_a_stream_error_event_then_done() {
    let (frames, worker) = frames_of_a_chat_stream_cut_with(connection_lost()).await;

    // The response ends with the error event, typed as the engine's failure,
    // then [DONE], the shape clients already parse.
    let error = error_event_before_done(&frames);
    assert_eq!(error["error"]["type"], "stream_error");
    assert_eq!(
        error["error"]["message"],
        "Stream error: h2 protocol error: error reading a body from connection"
    );
    // The worker that ended the stream is charged the failure.
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test]
async fn chat_stream_the_engine_rejects_after_its_first_chunk_is_the_requests_fault() {
    let (frames, worker) = frames_of_a_chat_stream_cut_with(tonic::Status::invalid_argument(
        "the grammar does not compile",
    ))
    .await;

    // The event is typed as a failed dispatch of the same status would have
    // been, and the worker, which did nothing wrong, is not charged.
    let error = error_event_before_done(&frames);
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(
        error["error"]["message"],
        "Stream error: the grammar does not compile"
    );
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

/// The load guards a processor is handed ride on the body it builds: the
/// worker stays loaded after the processor returns, read to the end or
/// dropped unread, and is unloaded when the body goes.
#[tokio::test]
async fn the_load_guards_of_a_chat_stream_go_with_its_body() {
    for read_to_the_end in [true, false] {
        let (stream, server) =
            scripted_stream(vec![chunk(0, "Hi"), complete(0, "stop")], "0").await;
        let worker = breaker_worker();
        let selection = context::WorkerSelection::Single {
            worker: Arc::clone(&worker).into(),
        };
        let guards = context::LoadGuards::new(&selection, None);
        assert_eq!(worker.load(), 1, "the dispatch loaded the worker");
        let source =
            utils::StreamSource::new(Some(&selection), &dispatch(), metrics_labels::ENDPOINT_CHAT);
        let response = Arc::new(processor())
            .process_streaming_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                chat_spec(false),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                Some(guards),
                source,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            worker.load(),
            1,
            "the guards ride on the body (read_to_the_end={read_to_the_end})"
        );
        if read_to_the_end {
            let body = http_body_util::BodyExt::collect(response.into_body())
                .await
                .expect("the SSE body")
                .to_bytes();
            let text = std::str::from_utf8(&body).expect("UTF-8 SSE");
            assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
        } else {
            drop(response);
        }
        assert_eq!(
            worker.load(),
            0,
            "the body took the guards with it (read_to_the_end={read_to_the_end})"
        );
        server.abort();
    }
}

/// A completion stream refused before its first frame (the execution result
/// is no stream) carries its load guards on the refusal's body all the same.
#[tokio::test]
async fn the_load_guards_of_a_completion_stream_refused_before_its_first_frame_go_with_its_body() {
    let worker = breaker_worker();
    let selection = context::WorkerSelection::Single {
        worker: Arc::clone(&worker).into(),
    };
    let guards = context::LoadGuards::new(&selection, None);
    let request: openai_protocol::completion::CompletionRequest = serde_json::from_value(
        serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true}),
    )
    .unwrap();
    let nested = context::ExecutionResult::Batch {
        results: vec![context::ExecutionResult::Batch {
            results: Vec::new(),
        }],
    };
    let response = Arc::new(processor())
        .process_completion_streaming_response(
            nested,
            CompletionResponseSpec::new(&request, Vec::new()),
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            None,
            Some(guards),
            utils::StreamSource::new(
                Some(&selection),
                &dispatch(),
                metrics_labels::ENDPOINT_COMPLETIONS,
            ),
        )
        .await;
    assert_eq!(worker.load(), 1, "the refusal's body holds the guards");
    let body = http_body_util::BodyExt::collect(response.into_body())
        .await
        .expect("the SSE body")
        .to_bytes();
    let text = std::str::from_utf8(&body).expect("UTF-8 SSE");
    assert!(
        text.contains("Nested batch or embedding result in completion streaming"),
        "{text}"
    );
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    assert_eq!(worker.load(), 0, "the body took the guards with it");
}

/// Two calls in the `qwen` tool format, one per chunk.
const TWO_CALLS: [&str; 2] = [
    "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": 1}}\n</tool_call>",
    "\n<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": 2}}\n</tool_call>",
];

/// Two calls as JSON constrained output for a forced choice.
const TWO_JSON_CALLS: [&str; 2] = [
    "[{\"name\": \"lookup\", \"parameters\": {\"q\": 1}}",
    ", {\"name\": \"lookup\", \"parameters\": {\"q\": 2}}]",
];

fn single_call_request() -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "eof-test", "messages": [], "stream": true, "tool_choice": "required",
        "parallel_tool_calls": false, "stream_options": {"include_usage": true},
        "tools": [{"type": "function", "function": {
            "name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
        }}]
    })).expect("single-call request")
}

fn single_call_spec(format: &str) -> ChatResponseSpec {
    chat_with_format(&single_call_request(), Some(format), None, "", false)
}

#[tokio::test]
async fn single_tool_call_can_close_without_a_marker_under_a_named_json_schema() {
    let mut request = single_call_request();
    request.tool_choice = Some(
        serde_json::from_value(serde_json::json!({
            "type": "function", "function": {"name": "lookup"}
        }))
        .unwrap(),
    );
    let spec = chat_with_format(&request, Some("json"), None, "", true);
    let frames = vec![chunk(0, r#"{"q":"rain"}"#), complete(0, "length")];
    let (result, events) = chat_events_with_spec(frames, spec, "0").await;
    result.unwrap();
    assert_eq!(
        events
            .iter()
            .find_map(|e| e["choices"][0]["finish_reason"].as_str()),
        Some("tool_calls"),
        "{events:?}"
    );
}

#[tokio::test]
async fn single_tool_call_stops_at_the_first_closed_call_across_formats() {
    for (format, output) in [
        ("glm", "<tool_call>lookup<arg_key>q</arg_key><arg_value>rain</arg_value></tool_call>"),
        ("qwen3", "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"q\":\"rain\"}}\n</tool_call>"),
        ("kimi_k2", concat!(
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0",
            "<|tool_call_argument_begin|>{\"q\":\"rain\"}<|tool_call_end|><|tool_calls_section_end|>",
        )),
        ("deepseek_v4", concat!(
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"lookup\">\n",
            "<｜DSML｜parameter name=\"q\" string=\"true\">rain</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        )),
        ("json", r#"[{"name":"lookup","parameters":{"q":"rain"}}]"#),
    ] {
        // Split inside the argument. Reading through Complete would give
        // "length" instead of the local tool-call finish.
        let at = output.find("rain").unwrap() + 2;
        let frames = vec![
            chunk(0, &output[..at]),
            chunk(0, &output[at..]),
            complete(0, "length"),
        ];
        let (result, events) = chat_events_with_spec(frames, single_call_spec(format), "0").await;
        assert!(result.is_ok(), "{format}: {result:?}");
        let args: String = delta_tool_calls(&events).iter()
            .filter_map(|call| call["function"]["arguments"].as_str())
            .collect();
        assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), serde_json::json!({"q":"rain"}), "{format}");
        assert_eq!(
            events.iter().find_map(|e| e["choices"][0]["finish_reason"].as_str()),
            Some("tool_calls"), "{format}: {events:?}"
        );
    }
}

#[tokio::test]
async fn single_tool_call_finishes_before_the_worker_sends_complete() {
    use mock_worker::{admin_ops::AdminOps, config::SchedulerWire};
    use smg_grpc_client::sglang_scheduler::{
        proto as scheduler, AbortOnDropStream as SchedulerStream, SglangSchedulerClient,
    };

    use crate::routers::grpc::test_engine::mock_engine_on_wire;

    let first = "<tool_call>lookup<arg_key>q</arg_key><arg_value>ra";
    let last = "in</arg_value></tool_call>extra<tool_call>lookup<arg_key>";
    let (url, server) = mock_engine_on_wire("eof-test", SchedulerWire::Sglang).await;
    let client = SglangSchedulerClient::connect(&url).await.unwrap();
    let port = url.rsplit_once(':').unwrap().1;
    let ops = AdminOps::find(&format!("grpc:{port}")).unwrap();
    let before = ops.status()["aborts"]["count"].as_u64().unwrap();
    let mut generated = 0;
    let frames = [first, last].map(|text| {
        let token_ids: Vec<_> = text.chars().map(u32::from).collect();
        generated += token_ids.len() as u32;
        Ok(data_frame(&scheduler::GenerateResponse {
            response: Some(scheduler::generate_response::Response::Chunk(
                scheduler::GenerateStreamChunk {
                    token_ids,
                    // The worker's count lags the IDs and no Complete will correct it.
                    completion_tokens: generated - 1,
                    prompt_tokens: 7,
                    ..Default::default()
                },
            )),
            ..Default::default()
        }))
    });
    // The worker never sends Complete. Leave the stream armed so the mock
    // receives the real Abort RPC when the gateway drops it.
    let stream = ProtoStream::Sglang(SchedulerStream::new(
        decoded_stream(stream::iter(frames).chain(stream::pending())),
        dispatch().request_id,
        client,
    ));
    let response = Arc::new(StreamingProcessor::new("sglang"))
        .process_streaming_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            single_call_spec("glm"),
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            false,
            None,
            None,
            utils::StreamSource::new(None, &dispatch(), metrics_labels::ENDPOINT_CHAT),
        )
        .await;
    let body = timeout(
        Duration::from_secs(5),
        http_body_util::BodyExt::collect(response.into_body()),
    )
    .await
    .expect("the first closed call ends the stream")
    .unwrap()
    .to_bytes();
    let text = std::str::from_utf8(&body).unwrap();
    let data = text
        .strip_suffix("data: [DONE]\n\n")
        .expect("SSE terminator");
    let events: Vec<Value> = data
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|json| serde_json::from_str(json).unwrap())
        .collect();
    timeout(Duration::from_secs(5), async {
        while ops.status()["aborts"]["count"] == before {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the worker received Abort");
    let aborts = &ops.status()["aborts"];
    assert_eq!(aborts["count"], before + 1);
    assert_eq!(
        aborts["request_ids"].as_array().unwrap().last().unwrap(),
        &dispatch().request_id
    );
    server.abort();
    assert_eq!(chat_text(&events, 0, "content"), "");
    let calls = delta_tool_calls(&events);
    assert!(calls.iter().all(|call| call["index"] == 0));
    let args: String = calls
        .iter()
        .filter_map(|call| call["function"]["arguments"].as_str())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        serde_json::json!({"q":"rain"})
    );
    assert_eq!(
        events
            .iter()
            .find_map(|e| e["choices"][0]["finish_reason"].as_str()),
        Some("tool_calls")
    );
    assert_eq!(
        events.last().unwrap()["usage"]["completion_tokens"],
        first.len() + last.len()
    );
}

#[tokio::test]
async fn single_tool_call_does_not_finish_on_a_cut_or_malformed_call() {
    for end in ["", "</tool_call>"] {
        let frames = vec![
            chunk(0, "<tool_call>lookup<arg_key>q</arg_key><arg_value>rain"),
            chunk(0, end),
            complete(0, "length"),
        ];
        let (result, events) = chat_events_with_spec(frames, single_call_spec("glm"), "0").await;
        result.unwrap();
        assert_eq!(
            events
                .iter()
                .find_map(|e| e["choices"][0]["finish_reason"].as_str()),
            Some("length"),
            "{events:?}"
        );
    }
}

#[tokio::test]
async fn single_tool_call_keeps_scored_text_and_logprobs_together() {
    let output = format!("{}TAIL", TWO_CALLS[0]);
    for requested in [true, false] {
        let mut request = single_call_request();
        request.logprobs = requested;
        let spec = chat_with_format(&request, Some("qwen3"), None, "", false);
        let frames = vec![chunk_with_logprobs(0, &output), complete(0, "stop")];
        let (result, events) = chat_events_with_spec(frames, spec, "0").await;
        result.unwrap();
        assert_eq!(logprob_carriers(&events), [("tool_calls", output.clone())]);
        assert_eq!(
            chat_text(&events, 0, "content"),
            "TAIL",
            "logprobs={requested}"
        );
    }
}

#[tokio::test]
async fn single_tool_call_keeps_scored_text_released_by_a_later_chunk() {
    let mut spec = single_call_spec("glm");
    spec.stop = Some(StringOrArray::String("</tool_call>TAILSTOP".into()));
    let scored = "<tool_call>lookup<arg_key>q</arg_key><arg_value>rain</arg_value></tool_call>TAIL";
    // The stop decoder holds the closing tag and TAIL until X rules out the stop.
    let frames = vec![
        chunk_with_logprobs(0, scored),
        chunk(0, "X"),
        complete(0, "stop"),
    ];
    let (result, events) = chat_events_with_spec(frames, spec, "0").await;
    result.unwrap();
    assert_eq!(logprob_carriers(&events)[0].1, scored);
    assert_eq!(chat_text(&events, 0, "content"), "TAILX");
}

#[tokio::test]
async fn single_tool_call_usage_excludes_reasoning_after_the_close() {
    let mut request = single_call_request();
    request.separate_reasoning = true;
    request
        .stream_options
        .as_mut()
        .unwrap()
        .continuous_usage_stats = Some(true);
    let spec = chat_with_format(&request, Some("qwen3"), None, "", false);
    let output = format!("<think>why</think>{}<think>extra</think>", TWO_CALLS[0]);
    let frames = vec![chunk(0, &output), complete(0, "length")];
    let (result, events) = chat_events_with_spec(frames, spec, "0").await;
    result.unwrap();
    assert_eq!(chat_text(&events, 0, "reasoning_content"), "why");
    let reasoning = events
        .iter()
        .find(|e| e["choices"][0]["delta"]["reasoning_content"].is_string())
        .unwrap();
    let last = events.last().unwrap();
    for event in [reasoning, last] {
        assert_eq!(
            event["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }
    assert_eq!(last["usage"]["completion_tokens"], output.len());
}

#[tokio::test]
async fn single_tool_call_stop_leaves_ineligible_streams_unchanged() {
    let mut batch = single_call_spec("glm");
    batch.expected_choices = 2;
    let mut parallel = single_call_spec("glm");
    parallel.first_tool_call_only = false;
    let mut auto = single_call_spec("glm");
    auto.tool_choice = None;
    let mut scores = single_call_spec("glm");
    scores.logprobs = true;
    let mut minimum = single_call_spec("glm");
    minimum.min_tokens = 512;
    for spec in [batch, parallel, auto, scores, minimum] {
        let mut frames = vec![
            chunk(
                0,
                "<tool_call>lookup<arg_key>q</arg_key><arg_value>rain</arg_value></tool_call>",
            ),
            chunk(0, "tail"),
            complete(0, "length"),
        ];
        let multiple = spec.expected_choices > 1;
        if multiple {
            frames.extend([chunk(1, "other"), complete(1, "stop")]);
        }
        let (result, events) = chat_events_with_spec(frames, spec, "0").await;
        result.unwrap();
        assert_eq!(chat_text(&events, 0, "content"), "tail");
        if multiple {
            assert_eq!(chat_text(&events, 1, "content"), "other");
        }
    }
}

/// `parallel_tool_calls: false` streams the first of the calls a model
/// writes; unset or true, all of them.
#[tokio::test]
async fn chat_stream_with_parallel_tool_calls_false_has_the_first_call() {
    for (parallel, calls) in [(None, 2), (Some(true), 2), (Some(false), 1)] {
        let request = serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
            "model": "eof-test", "messages": [], "stream": true,
            "parallel_tool_calls": parallel,
            "tools": [{"type": "function", "function": {
                "name": "lookup", "parameters": {"type": "object", "properties": {}}
            }}]
        }))
        .expect("chat request");
        let frames = vec![
            chunk(0, TWO_CALLS[0]),
            chunk(0, TWO_CALLS[1]),
            complete(0, "stop"),
        ];
        let (stream, server) = scripted_stream(frames, "0").await;
        let (tx, rx) = sse_channel();
        let processor = StreamingProcessor::new("vllm");
        let result = processor
            .process_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                chat_with_format(&request, Some("qwen3"), None, "", false),
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        let mut arguments: Vec<String> = Vec::new();
        for call in delta_tool_calls(&events) {
            let index = call["index"].as_u64().unwrap() as usize;
            if index == arguments.len() {
                arguments.push(String::new());
            }
            arguments[index].push_str(call["function"]["arguments"].as_str().unwrap_or(""));
        }
        assert_eq!(arguments.len(), calls, "{parallel:?}: {events:?}");
        assert_eq!(
            serde_json::from_str::<Value>(&arguments[0]).unwrap(),
            serde_json::json!({"q":1}),
            "{parallel:?}"
        );
        let finish = events
            .iter()
            .find_map(|event| event["choices"][0]["finish_reason"].as_str());
        assert_eq!(finish, Some("tool_calls"), "{parallel:?}");
    }
}

/// The `tool_use` inputs of a Messages response to `texts` with
/// `tool_choice`, unary or streamed.
async fn messages_tool_inputs(tool_choice: &Value, texts: &[&str], stream: bool) -> Vec<Value> {
    let request = serde_json::from_value::<messages::CreateMessageRequest>(serde_json::json!({
        "model": "eof-test", "max_tokens": 16, "tool_choice": tool_choice,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}]
    }))
    .expect("messages request");
    let mut spec = MessagesResponseSpec::from(&request);
    let asks = Asks::for_messages(&request, false);
    let forced = asks.choice().is_some_and(|choice| choice.forces_call());
    spec.symphony = output_assignment(asks, Some("qwen3"), None, "", forced);
    let mut last = complete(0, "stop");
    if let Some(GenerationEvent::Complete(complete)) = &mut last.response {
        complete.output_ids = texts.concat().chars().map(u32::from).collect();
    }
    let mut frames: Vec<_> = texts.iter().map(|text| chunk(0, text)).collect();
    frames.push(last);
    let answer = messages_answer(
        frames,
        spec,
        dispatch(),
        Arc::new(CharacterTokenizer::default()),
        stream,
    )
    .await;
    if stream {
        let mut inputs: Vec<String> = Vec::new();
        for event in &answer {
            if event["content_block"]["type"] == "tool_use" {
                inputs.push(String::new());
            }
            if let Some(json) = event["delta"]["partial_json"].as_str() {
                inputs.last_mut().unwrap().push_str(json);
            }
        }
        inputs
            .iter()
            .map(|json| serde_json::from_str(json).unwrap())
            .collect()
    } else {
        answer
            .iter()
            .filter(|block| block["type"] == "tool_use")
            .map(|block| block["input"].clone())
            .collect()
    }
}

/// `disable_parallel_tool_use: true` returns the first of the calls a model
/// writes, unary and streamed; otherwise all of them.
#[tokio::test]
async fn messages_with_parallel_tool_use_disabled_have_the_first_call() {
    let both = [serde_json::json!({"q": 1}), serde_json::json!({"q": 2})];
    for stream in [false, true] {
        for (tool_choice, texts, inputs) in [
            (serde_json::json!({"type": "auto"}), TWO_CALLS, &both[..]),
            (
                serde_json::json!({"type": "auto", "disable_parallel_tool_use": false}),
                TWO_CALLS,
                &both[..],
            ),
            (
                serde_json::json!({"type": "auto", "disable_parallel_tool_use": true}),
                TWO_CALLS,
                &both[..1],
            ),
            (
                serde_json::json!({"type": "any"}),
                TWO_JSON_CALLS,
                &both[..],
            ),
            (
                serde_json::json!({"type": "any", "disable_parallel_tool_use": true}),
                TWO_JSON_CALLS,
                &both[..1],
            ),
        ] {
            assert_eq!(
                messages_tool_inputs(&tool_choice, &texts, stream).await,
                inputs,
                "{tool_choice} stream={stream}"
            );
        }
    }
}

#[tokio::test]
async fn completion_logprobs_go_out_with_a_chunk_whose_text_is_held() {
    let (wire, events) = completion_events(
        vec![
            chunk_with_logprobs(0, "ab"),
            chunk_with_logprobs(0, "z"),
            complete(0, "stop"),
        ],
        serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true,
            "max_tokens":4, "logprobs":2, "stop":"zz"}),
    )
    .await;
    assert!(
        !events.iter().any(|event| event.get("error").is_some()),
        "{wire}"
    );
    let scored: Vec<&Value> = events
        .iter()
        .filter(|event| event["choices"][0]["logprobs"].is_object())
        .collect();
    assert_eq!(scored.len(), 2, "{wire}");
    assert_eq!(scored[1]["choices"][0]["text"], "", "{wire}");
    assert_eq!(
        scored[1]["choices"][0]["logprobs"]["tokens"],
        serde_json::json!(["z"]),
        "{wire}"
    );
    assert_eq!(
        scored[1]["choices"][0]["logprobs"]["text_offset"],
        serde_json::json!([2]),
        "{wire}"
    );
    let text: String = events
        .iter()
        .filter_map(|event| event["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, "abz", "the held character arrives at the end: {wire}");
}

/// A `logprobs` completion whose second chunk carries a logprobs message of
/// zero positions and no token (a wire may send it empty): the chunk that
/// scored two positions goes out with them, and no event carries empty lists.
#[tokio::test]
async fn completion_logprobs_go_out_with_the_chunks_that_scored_a_position() {
    let mut unscored = chunk_of_ids(0, Vec::new());
    if let Some(GenerationEvent::Chunk(chunk)) = &mut unscored.response {
        chunk.output_logprobs = Some(proto::OutputLogProbs::default());
    }
    let (wire, events) = completion_events(
        vec![chunk_with_logprobs(0, "ab"), unscored, complete(0, "stop")],
        serde_json::json!({"model":"eof-test", "prompt":"test", "stream":true,
            "max_tokens":4, "logprobs":2}),
    )
    .await;
    assert!(
        !events.iter().any(|event| event.get("error").is_some()),
        "{wire}"
    );
    let scored: Vec<&Value> = events
        .iter()
        .filter(|event| event["choices"][0]["logprobs"].is_object())
        .collect();
    assert!(
        !events.iter().any(|event| {
            event["choices"][0]["logprobs"]["tokens"]
                .as_array()
                .is_some_and(Vec::is_empty)
        }),
        "an event carried empty logprobs lists: {wire}"
    );
    assert_eq!(scored.len(), 1, "{wire}");
    assert_eq!(
        scored[0]["choices"][0]["logprobs"]["tokens"],
        serde_json::json!(["a", "b"]),
        "{wire}"
    );
}

/// A structured JSON response keeps the Inkling framing spellings inside its
/// strings, streamed (split inside a quoted spelling) and complete, while the
/// framing outside the strings still separates reasoning from content.
#[tokio::test]
async fn chat_json_mode_preserves_literals_in_streaming_and_complete_responses() {
    let payload = r#"{"value":"α<|content_thinking|>quoted<|end_message|>"}"#;
    let framed = format!(
        "<|content_thinking|>check<|end_message|>\
         <|message_model|><|content_text|>{payload}<|end_message|>"
    );
    for response_format in [
        serde_json::json!({"type": "json_object"}),
        serde_json::json!({"type": "json_schema", "json_schema": {
            "name": "answer", "schema": {"type": "object"}
        }}),
    ] {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "eof-test", "messages": [], "response_format": response_format,
            "separate_reasoning": true, "stream": true, "n": 2
        }))
        .unwrap();
        let spec = chat_with_format(&request, Some("inkling"), None, "<|message_model|>", false);
        assert!(spec.symphony.json_answer);
        let (stream, server) = scripted_stream(
            vec![
                chunk(0, "<|content_text|>{\"value\":\"α<|content_thi"),
                chunk(1, &framed),
                chunk(0, "nking|>quoted<|end_message|>\"}<|end_message|>"),
                complete(1, "stop"),
                complete(0, "stop"),
            ],
            "0",
        )
        .await;
        let (tx, rx) = sse_channel();
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
        let result = StreamingProcessor::new("vllm")
            .process_streaming_chunks(
                stream,
                dispatch(),
                tokenizer.clone(),
                (None, None, false, false, false),
                spec.clone(),
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(chat_text(&events, 0, "content"), payload);
        assert_eq!(chat_text(&events, 1, "content"), payload);
        assert_eq!(chat_text(&events, 0, "reasoning_content"), "");
        assert_eq!(chat_text(&events, 1, "reasoning_content"), "check");

        let complete = ProtoGenerateComplete::Vllm(Box::new(proto::GenerateComplete {
            output_ids: framed.chars().map(u32::from).collect(),
            finish_reason: "stop".to_string(),
            ..Default::default()
        }));
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let (choice, _) = ResponseProcessor::new()
            .process_single_choice(
                "test-request",
                &complete,
                0,
                &spec,
                "eof-test",
                &tokenizer,
                &mut decoder,
            )
            .await
            .unwrap();
        assert_eq!(choice.message.content.as_deref(), Some(payload));
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("check"));
    }
}

/// With tools offered, a structured JSON response keeps a quoted tool-call
/// spelling as content, streamed (split inside the spelling) and complete:
/// the tool parser does not read it as a call or drop framing spellings.
#[tokio::test]
async fn chat_json_mode_with_tools_keeps_quoted_tool_markers_as_content() {
    let payload = concat!(
        r#"{"value":"<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{}}"#,
        r#"<|end_message|> and <|content_thinking|>x"}"#
    );
    let framed = format!("<|content_text|>{payload}<|end_message|>");
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "eof-test", "messages": [],
        "response_format": {"type": "json_object"},
        "tools": [{"type": "function", "function": {
            "name": "lookup", "parameters": {"type": "object"}
        }}],
        "separate_reasoning": true, "stream": true
    }))
    .unwrap();
    let spec = chat_with_format(&request, Some("inkling"), None, "<|message_model|>", false);
    assert!(spec.symphony.json_answer && spec.tools.is_some());
    let split = framed.find("tool_json").unwrap();
    let (stream, server) = scripted_stream(
        vec![
            chunk(0, &framed[..split]),
            chunk(0, &framed[split..]),
            complete(0, "stop"),
        ],
        "0",
    )
    .await;
    let (tx, rx) = sse_channel();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let result = StreamingProcessor::new("vllm")
        .process_streaming_chunks(
            stream,
            dispatch(),
            tokenizer.clone(),
            (None, None, false, false, false),
            spec.clone(),
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(chat_text(&events, 0, "content"), payload, "{events:?}");
    assert!(
        events.iter().all(|event| {
            let choice = &event["choices"][0];
            choice["delta"]["tool_calls"].is_null() && choice["finish_reason"] != "tool_calls"
        }),
        "{events:?}"
    );

    let complete = ProtoGenerateComplete::Vllm(Box::new(proto::GenerateComplete {
        output_ids: framed.chars().map(u32::from).collect(),
        finish_reason: "stop".to_string(),
        ..Default::default()
    }));
    let mut decoder = StopSequenceDecoder::new(
        tokenizer.clone(),
        llm_tokenizer::StopSequenceConfig::default(),
        false,
    );
    let (choice, _) = ResponseProcessor::new()
        .process_single_choice(
            "test-request",
            &complete,
            0,
            &spec,
            "eof-test",
            &tokenizer,
            &mut decoder,
        )
        .await
        .unwrap();
    assert_eq!(choice.message.content.as_deref(), Some(payload));
    assert!(choice.message.tool_calls.is_none());
}
