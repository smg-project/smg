//! The stream state machines under a benchmark: engine streams of pre-encoded gRPC frames, decoded
//! by the client's codec with no socket, written to the bounded SSE channel.

#![expect(
    clippy::expect_used,
    reason = "a benchmark fixture: a failure of its own plumbing is a failure, not a measurement"
)]

use std::sync::Arc;

use axum::http::{HeaderMap, HeaderValue, StatusCode};
use bytes::{BufMut, Bytes};
use futures::{stream, Stream, StreamExt as _};
use http_body::Frame;
use http_body_util::StreamBody;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::{
    chat::ChatCompletionRequest, common::StringOrArray, completion::CompletionRequest,
    profile::ProviderProfile,
};
use prost::Message as ProstMessage;
use serde_json::json;
use smg_grpc_client::{
    codec::SizedProstCodec,
    vllm_engine::{
        proto, proto::generate_response::Response as GenerationEvent, AbortOnDropStream,
        VllmEngineClient,
    },
};
use symphony::{
    formats::{qwen3, Table},
    grammar::GrammarStart,
    CallSyntax,
};
use tokio::{net::TcpListener, task::JoinHandle};
use tonic::{
    codec::Codec,
    service::Routes,
    transport::{server::TcpIncoming, Server},
};

use super::{
    character_tokenizer::{CharacterTokenizer, MarkerTokens},
    GenerateStreamContext, StreamingProcessor,
};
use crate::routers::{
    common::sse::{sse_channel, SseReceiver},
    grpc::{
        context::DispatchMetadata,
        proto_wrapper::ProtoStream,
        regular::symphony::{
            assign_for, reasoning_open_for, Asks, Assignment, Forbids, Reading, StopRest,
        },
        spec::{ChatResponseSpec, CompletionResponseSpec, MessagesResponseSpec},
        utils::create_stop_decoder,
    },
};

const MODEL: &str = "bench-model";
const COMPLETION_PROMPT: &str = "Say hello";

/// The engine's side of one request, pre-encoded as one gRPC data frame per message: a one-token
/// chunk per character, then the `stop` completion.
pub struct EngineScript {
    frames: Vec<Bytes>,
    tokens: usize,
}

impl EngineScript {
    /// One chunk per character of `text` (a token under the character tokenizer), then the
    /// completion of choice 0.
    pub fn single_tokens(text: &str) -> Self {
        let tokens = text.chars().count();
        let mut frames: Vec<Bytes> = text
            .chars()
            .map(|character| data_frame(&chunk(u32::from(character))))
            .collect();
        frames.push(data_frame(&complete(tokens)));
        Self { frames, tokens }
    }

    /// [`Self::single_tokens`] with each chunk carrying its token's logprobs: the sampled logprob
    /// and `candidates` ranked alternatives.
    pub fn single_tokens_with_logprobs(text: &str, candidates: u32) -> Self {
        let tokens = text.chars().count();
        let mut frames: Vec<Bytes> = text
            .chars()
            .map(|character| data_frame(&chunk_with_logprobs(u32::from(character), candidates)))
            .collect();
        frames.push(data_frame(&complete(tokens)));
        Self { frames, tokens }
    }

    /// One chunk per token id of `ids`, then the completion of choice 0.
    pub fn of_ids(ids: &[u32]) -> Self {
        let mut frames: Vec<Bytes> = ids.iter().map(|&id| data_frame(&chunk(id))).collect();
        frames.push(data_frame(&complete(ids.len())));
        Self {
            frames,
            tokens: ids.len(),
        }
    }

    /// The number of tokens in the script, one per chunk.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    fn reading(&self) -> impl Stream<Item = Result<Frame<Bytes>, tonic::Status>> + Send + 'static {
        stream::iter(self.frames.clone())
            .map(|frame| Ok(Frame::data(frame)))
            .chain(stream::iter([Ok(trailers_frame())]))
    }
}

fn chunk(id: u32) -> proto::GenerateResponse {
    proto::GenerateResponse {
        response: Some(GenerationEvent::Chunk(proto::GenerateStreamChunk {
            index: 0,
            token_ids: vec![id],
            completion_tokens: 1,
            ..Default::default()
        })),
    }
}

fn chunk_with_logprobs(id: u32, candidates: u32) -> proto::GenerateResponse {
    let value = |k: u32| -0.5 - f32::from(u8::try_from(k).unwrap_or(u8::MAX));
    proto::GenerateResponse {
        response: Some(GenerationEvent::Chunk(proto::GenerateStreamChunk {
            index: 0,
            token_ids: vec![id],
            completion_tokens: 1,
            output_logprobs: Some(proto::OutputLogProbs {
                token_logprobs: vec![-0.125],
                token_ids: vec![id],
                top_logprobs: vec![proto::TopLogProbs {
                    values: (0..candidates).map(value).collect(),
                    token_ids: (0..candidates).map(|k| id + 1 + k).collect(),
                }],
            }),
            ..Default::default()
        })),
    }
}

fn complete(tokens: usize) -> proto::GenerateResponse {
    proto::GenerateResponse {
        response: Some(GenerationEvent::Complete(proto::GenerateComplete {
            index: 0,
            finish_reason: "stop".to_string(),
            prompt_tokens: 8,
            completion_tokens: u32::try_from(tokens).unwrap_or(u32::MAX),
            ..Default::default()
        })),
    }
}

fn data_frame<M: ProstMessage>(message: &M) -> Bytes {
    let encoded = message.encode_to_vec();
    let mut frame = Vec::with_capacity(encoded.len() + 5);
    frame.put_u8(0);
    frame.put_u32(u32::try_from(encoded.len()).unwrap_or(u32::MAX));
    frame.extend_from_slice(&encoded);
    Bytes::from(frame)
}

fn trailers_frame() -> Frame<Bytes> {
    let mut trailers = HeaderMap::new();
    trailers.insert("grpc-status", HeaderValue::from_static("0"));
    Frame::trailers(trailers)
}

/// A chat request whose `tool_choice` forces a call, with its model's table and the response spec
/// carrying the reader the gateway assigns.
pub struct ForcedChat {
    request: ChatCompletionRequest,
    table: Table,
    prompt: &'static str,
    schema: (String, String),
    spec: ChatResponseSpec,
}

impl ForcedChat {
    /// The forced-call request on a model whose table reads a thought (Qwen3), reasoning separated.
    pub fn on_a_thought_table(named: bool) -> Self {
        Self::new(Table::Qwen3, "<|im_start|>assistant\n", named, true)
    }

    /// The forced-call request on a model whose table reads no thought (Llama 4); no reasoning is
    /// separated.
    pub fn on_a_plain_table(named: bool) -> Self {
        Self::new(
            Table::Llama4,
            "<|header_start|>assistant<|header_end|>",
            named,
            false,
        )
    }

    fn new(table: Table, prompt: &'static str, named: bool, separate_reasoning: bool) -> Self {
        let tool_choice = if named {
            json!({"type": "function", "function": {"name": "lookup"}})
        } else {
            json!("required")
        };
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "separate_reasoning": separate_reasoning,
            "tool_choice": tool_choice,
            "tools": [{"type": "function", "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }}]
        }))
        .expect("a chat request");
        let schema = if named {
            r#"{"type":"object","properties":{"q":{"type":"string"}}}"#
        } else {
            r#"{"type":"array","minItems":1,"items":{"type":"object"}}"#
        };
        let mut forced = Self {
            spec: ChatResponseSpec::from(&request),
            request,
            table,
            prompt,
            schema: ("json_schema".to_string(), schema.to_string()),
        };
        forced.spec.symphony = forced.assignment();
        forced
    }

    /// Whether the gateway assigns this model's table as the response's reader.
    pub fn assign(&self) -> bool {
        self.assignment().table() == self.table.name()
    }

    fn assignment(&self) -> Assignment {
        assign_for(
            Reading(self.table.shared(), false),
            Asks::Chat(&self.request),
            Some(&self.schema),
            self.prompt,
            ProviderProfile::for_model(MODEL),
            || GrammarStart::Unknown,
        )
    }
}

/// A streamed chat request on a model that thinks (Qwen3) with its `stop` strings, as the gateway
/// prepares it.
pub struct StoppedChat {
    spec: ChatResponseSpec,
    stop: Option<StringOrArray>,
    tokenizer: Arc<dyn Tokenizer>,
}

impl StoppedChat {
    /// With no `stops` the request carries no `stop` at all.
    pub fn new(stops: &[&str]) -> Self {
        Self::prepared(stops, true)
    }

    /// [`Self::new`] with thinking switched off, which leaves its stops unrested.
    pub fn without_thinking(stops: &[&str]) -> Self {
        Self::prepared(stops, false)
    }

    fn prepared(stops: &[&str], thinking: bool) -> Self {
        const PROMPT: &str = "<|im_start|>assistant\n";
        let mut request = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "separate_reasoning": true
        });
        if !stops.is_empty() {
            request["stop"] = json!(stops);
        }
        let request: ChatCompletionRequest =
            serde_json::from_value(request).expect("a chat request");
        let stop = request.stop.clone();
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MarkerTokens::new(["<think>", "</think>"]));
        let format = Arc::new(qwen3(CallSyntax::Json));
        let read = Reading(Arc::clone(&format), false);
        let mut spec = ChatResponseSpec::from(&request);
        spec.symphony = Assignment {
            format,
            prompt: PROMPT.to_string(),
            forbids_calls: Forbids::Nothing,
            past_the_end: false,
            forcing: None,
            opener: None,
            forced_ids: None,
            json_answer: false,
            fold_reasoning: false,
            span: tracing::Span::none(),
            marked: None,
        };
        spec.stop_rest = StopRest::prepare(
            Some(&read),
            Some(reasoning_open_for(&read, PROMPT, false)),
            || !thinking,
            true,
            PROMPT,
            false,
            &create_stop_decoder(&tokenizer, stop.as_ref(), None, false, false, false),
        );
        Self {
            spec,
            stop,
            tokenizer,
        }
    }

    pub fn rests(&self) -> bool {
        self.spec.stop_rest.is_some()
    }

    pub fn script(&self, text: &str) -> EngineScript {
        let encoding = self.tokenizer.encode(text, false).expect("token ids");
        EngineScript::of_ids(encoding.token_ids())
    }
}

/// A tokenizer, response processor and loopback engine for streaming benchmarks.
pub struct StreamBench {
    processor: StreamingProcessor,
    tokenizer: Arc<dyn Tokenizer>,
    client: VllmEngineClient,
    peer: JoinHandle<()>,
    chat_symphony: ChatResponseSpec,
    chat_logprobs: ChatResponseSpec,
    chat_symphony_logprobs: ChatResponseSpec,
    completion: CompletionResponseSpec,
    messages: MessagesResponseSpec,
    messages_symphony: MessagesResponseSpec,
}

impl StreamBench {
    pub async fn start() -> Self {
        let (url, peer) = loopback_peer().await;
        let client = VllmEngineClient::connect(&url)
            .await
            .expect("a connection to the loopback peer");
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "separate_reasoning": true,
            "tools": [{"type": "function", "function": {
                "name": "lookup", "parameters": {"type": "object", "properties": {}}
            }}]
        }))
        .expect("a chat request");
        let chat = ChatResponseSpec::from(&request);
        let qwen3_assignment = || Assignment {
            format: Arc::new(qwen3(CallSyntax::Json)),
            prompt: "<|im_start|>assistant\n".to_string(),
            forbids_calls: Forbids::Nothing,
            past_the_end: false,
            forcing: None,
            opener: None,
            forced_ids: None,
            json_answer: false,
            fold_reasoning: false,
            span: tracing::Span::none(),
            marked: None,
        };
        let mut chat_symphony = chat;
        chat_symphony.symphony = qwen3_assignment();
        let logprobs_request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "logprobs": true,
            "top_logprobs": 5
        }))
        .expect("a chat request with logprobs");
        let chat_logprobs = ChatResponseSpec::from(&logprobs_request);
        let mut chat_symphony_logprobs = chat_logprobs.clone();
        chat_symphony_logprobs.symphony = qwen3_assignment();
        let completion_request: CompletionRequest = serde_json::from_value(json!({
            "model": MODEL, "prompt": COMPLETION_PROMPT, "stream": true
        }))
        .expect("a completion request");
        let processor = StreamingProcessor::new("vllm");
        let messages = MessagesResponseSpec {
            thinking_requested: true,
            thinking_text_returned: true,

            prompt_tokens: 8,
            max_tokens: 4096,
            context_window: None,
            has_tools: false,
            chat_tools: Vec::new().into(),
            stop_sequences: None,
            stop_token_ids: None,
            symphony: Assignment::plain(),
            stop_rest: None,
            first_tool_call_only: false,
        };
        let mut messages_symphony = messages.clone();
        messages_symphony.symphony = qwen3_assignment();
        Self {
            processor,
            tokenizer: Arc::new(CharacterTokenizer::default()),
            client,
            peer,
            chat_symphony,
            chat_logprobs,
            chat_symphony_logprobs,
            completion: CompletionResponseSpec::new(&completion_request, Vec::new()),
            messages,
            messages_symphony,
        }
    }

    /// A chat stream under Symphony's Qwen3 table: the bytes written.
    pub async fn chat_symphony(&self, script: &EngineScript) -> usize {
        self.chat_under(&self.chat_symphony, script).await
    }

    /// A chat stream of a request that forces a call, under the reader the gateway assigns: the
    /// bytes written.
    pub async fn chat_forced(&self, forced: &ForcedChat, script: &EngineScript) -> usize {
        self.chat_under(&forced.spec, script).await
    }

    /// A plain chat stream asking for logprobs with five candidates each (script from
    /// [`EngineScript::single_tokens_with_logprobs`]): the bytes written.
    pub async fn chat_logprobs(&self, script: &EngineScript) -> usize {
        self.chat_under(&self.chat_logprobs, script).await
    }

    /// [`Self::chat_logprobs`] under Symphony's Qwen3 table: the bytes written.
    pub async fn chat_symphony_logprobs(&self, script: &EngineScript) -> usize {
        self.chat_under(&self.chat_symphony_logprobs, script).await
    }

    /// A chat stream of a request with stop strings, decoded with its vocabulary: the bytes written.
    pub async fn chat_stopped(&self, chat: &StoppedChat, script: &EngineScript) -> usize {
        let stream = self.engine_stream(script);
        let (tx, rx) = sse_channel();
        let driven = async {
            let result = self
                .processor
                .process_streaming_chunks(
                    stream,
                    dispatch("chatcmpl-bench"),
                    Arc::clone(&chat.tokenizer),
                    (chat.stop.clone(), None, false, false, false),
                    chat.spec.clone(),
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            result
        };
        let (result, bytes) = tokio::join!(driven, drain(rx));
        assert!(result.is_ok(), "the chat stream failed: {result:?}");
        bytes
    }

    /// The tokenizer the streams decode with (a character is a token).
    pub fn tokenizer(&self) -> &Arc<dyn Tokenizer> {
        &self.tokenizer
    }

    async fn chat_under(&self, spec: &ChatResponseSpec, script: &EngineScript) -> usize {
        let stream = self.engine_stream(script);
        let (tx, rx) = sse_channel();
        let driven = async {
            let result = self
                .processor
                .process_streaming_chunks(
                    stream,
                    dispatch("chatcmpl-bench"),
                    Arc::clone(&self.tokenizer),
                    (None, None, false, false, false),
                    spec.clone(),
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            result
        };
        let (result, bytes) = tokio::join!(driven, drain(rx));
        assert!(result.is_ok(), "the chat stream failed: {result:?}");
        bytes
    }

    /// A completion stream: the bytes written.
    pub async fn completion(&self, script: &EngineScript) -> usize {
        let stream = self.engine_stream(script);
        let (tx, rx) = sse_channel();
        let driven = async {
            let result = self
                .processor
                .process_completion_streaming_chunks(
                    stream,
                    dispatch("cmpl-bench"),
                    Arc::clone(&self.tokenizer),
                    (None, None, false, false, false),
                    &self.completion,
                    COMPLETION_PROMPT,
                    0,
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            result.map(drop)
        };
        let (result, bytes) = tokio::join!(driven, drain(rx));
        assert!(result.is_ok(), "the completion stream failed: {result:?}");
        bytes
    }

    /// A generate stream: the bytes written.
    pub async fn generate(&self, script: &EngineScript) -> usize {
        let stream = self.engine_stream(script);
        let context = GenerateStreamContext {
            request_id: "gen-bench".to_string(),
            weight_version: "default".to_string(),
            return_logprob: false,
            backend_type: "bench",
            model: MODEL.to_string(),
            expected_choices: 1,
            dispatch_wait: None,
            selection: None,
        };
        let (tx, rx) = sse_channel();
        let driven = async {
            let result = StreamingProcessor::process_generate_streaming(
                Arc::clone(&self.tokenizer),
                stream,
                context,
                &tx,
                None,
            )
            .await;
            drop(tx);
            result
        };
        let (result, bytes) = tokio::join!(driven, drain(rx));
        assert!(result.is_ok(), "the generate stream failed: {result:?}");
        bytes
    }

    /// A plain Messages stream with thinking requested: the bytes written.
    pub async fn messages(&self, script: &EngineScript) -> usize {
        self.messages_under(&self.messages, script).await
    }

    /// [`Self::messages`] under Symphony's Qwen3 table: the bytes written.
    pub async fn messages_symphony(&self, script: &EngineScript) -> usize {
        self.messages_under(&self.messages_symphony, script).await
    }

    async fn messages_under(&self, spec: &MessagesResponseSpec, script: &EngineScript) -> usize {
        let stream = self.engine_stream(script);
        let (tx, rx) = sse_channel();
        let driven = async {
            let result = self
                .processor
                .process_messages_streaming_chunks(
                    stream,
                    dispatch("msg-bench"),
                    Arc::clone(&self.tokenizer),
                    (None, None, false, false, false),
                    spec.clone(),
                    &tx,
                    None,
                )
                .await;
            drop(tx);
            result
        };
        let (result, bytes) = tokio::join!(driven, drain(rx));
        assert!(result.is_ok(), "the Messages stream failed: {result:?}");
        bytes
    }

    /// Never dispatched to the peer, so dropping it aborts nothing.
    fn engine_stream(&self, script: &EngineScript) -> ProtoStream {
        let mut codec =
            SizedProstCodec::<proto::GenerateResponse, Box<proto::GenerateResponse>>::default();
        let decoded = tonic::Streaming::new_response(
            codec.decoder(),
            StreamBody::new(script.reading()),
            StatusCode::OK,
            None,
            None,
        );
        let stream = AbortOnDropStream::new(decoded, "bench".to_string(), self.client.clone());
        stream.mark_completed();
        ProtoStream::Vllm(stream)
    }
}

impl Drop for StreamBench {
    fn drop(&mut self) {
        self.peer.abort();
    }
}

fn dispatch(request_id: &str) -> DispatchMetadata {
    DispatchMetadata {
        request_id: request_id.to_string(),
        model: MODEL.to_string(),
        created: 1_700_000_000,
        weight_version: None,
        selection: None,
    }
}

async fn drain(mut rx: SseReceiver) -> usize {
    let mut bytes = 0;
    while let Some(frame) = rx.recv().await {
        bytes += frame.expect("an SSE write").len();
    }
    bytes
}

/// A loopback HTTP/2 peer with no service behind it, for the client to connect to so the
/// engine streams have an owner. It serves until the bench drops it.
#[expect(
    clippy::disallowed_methods,
    reason = "the peer's task is aborted with the bench that owns it; nothing waits for it"
)]
async fn loopback_peer() -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    let server = tokio::spawn(async move {
        let _ = Server::builder()
            .add_routes(Routes::default())
            .serve_with_incoming(TcpIncoming::from(listener))
            .await;
    });
    (format!("http://{addr}"), server)
}
