//! Shared driver for Responses tests that send scripted turns of the `gpt_oss`
//! table through the server-tool loop in plain and streamed forms.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, PoisonError,
    },
    time::Duration,
};

use axum::{
    body::to_bytes,
    http::{HeaderMap, HeaderValue, StatusCode},
};
use futures::stream;
use llm_tokenizer::{traits::Tokenizer, TokenizerRegistry};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::{json, Value};
use smg::{
    app_context::AppContext,
    config::{RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory, RouterTrait},
    tenant::TenantKey,
};
use smg_grpc_client::tokenspeed_scheduler::tokenspeed_proto as ts;
use smg_test_harness::{
    engine_answers::{TokenSpeedAnswers, TokenSpeedGenerateStream},
    grpc_harness::serve_engine,
    scripted_tokenizer::ScriptedTokenizer,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::time::timeout;
use tonic::{Request, Response, Status};
use ts::generate_response::Response as GenResp;

use crate::common;

/// The name marks the model for the reader's `gpt_oss` table.
const MODEL: &str = "gpt-oss-loop-usage-model";

pub(super) const ANSWER: &str = "<|channel|>final<|message|>The answer after the search<|return|>";

/// How a scripted generation ends.
#[derive(Clone, Copy)]
pub(super) enum End {
    /// The terminal frame, with this finish reason.
    Finish(&'static str),
    /// The stream ends before its terminal frame.
    Eof,
    /// The stream fails before its terminal frame.
    Fails,
}

/// One scripted generation.
#[derive(Clone)]
pub(super) struct Turn {
    pub(super) output_ids: Vec<u32>,
    pub(super) prompt_tokens: u32,
    pub(super) end: End,
}

/// The scripted tokenizer decodes its vocabulary from this id on.
const FIRST_ID: u32 = 100;

/// The format's markers, one token each, as a vocabulary of the format holds them.
const MARKERS: [&str; 7] = [
    "<|start|>",
    "<|end|>",
    "<|message|>",
    "<|channel|>",
    "<|constrain|>",
    "<|return|>",
    "<|call|>",
];

/// The tokens a generation of the format stops on. The vocabulary reports them as its
/// end-of-sequence tokens, so the gateway ends a turn's text at the first and hides it.
const STOPS: [&str; 2] = ["<|return|>", "<|call|>"];

/// The scripted vocabulary: the markers, then every ASCII character.
fn vocabulary() -> Vec<String> {
    MARKERS
        .iter()
        .map(|marker| (*marker).to_string())
        .chain((0..128u8).map(|byte| char::from(byte).to_string()))
        .collect()
}

/// The token ids of each text in the scripted vocabulary: a marker is one token and any other
/// character is one token.
pub(super) fn token_ids(texts: &[&str]) -> Vec<Vec<u32>> {
    texts
        .iter()
        .map(|text| {
            let mut ids = Vec::new();
            let mut rest = *text;
            while !rest.is_empty() {
                let marker = MARKERS
                    .iter()
                    .zip(FIRST_ID..)
                    .find_map(|(marker, id)| Some((id, rest.strip_prefix(*marker)?)));
                let (id, behind) = marker.unwrap_or_else(|| {
                    let mut characters = rest.chars();
                    let first = characters.next().map_or(0, u32::from);
                    assert!(first < 128, "the scripted vocabulary holds ASCII alone");
                    (FIRST_ID + MARKERS.len() as u32 + first, characters.as_str())
                });
                ids.push(id);
                rest = behind;
            }
            ids
        })
        .collect()
}

/// Answers its generations in order and counts them.
struct ScriptedTurns {
    turns: Vec<Turn>,
    generations: Arc<AtomicUsize>,
    /// The stop token ids of every request it received, in order.
    stop_token_ids: Arc<Mutex<Vec<Vec<u32>>>>,
}

#[tonic::async_trait]
impl TokenSpeedAnswers for ScriptedTurns {
    async fn generate(
        &self,
        request: Request<ts::GenerateRequest>,
    ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
        let request = request.into_inner();
        self.stop_token_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(
                request
                    .sampling_params
                    .map(|params| params.stop_token_ids)
                    .unwrap_or_default(),
            );
        let request_id = request.request_id;
        let generation = self.generations.fetch_add(1, Ordering::SeqCst);
        let Some(turn) = self.turns.get(generation) else {
            return Err(Status::unavailable("no generation is scripted"));
        };
        // Chunk counters are cumulative.
        let mut generated = 0;
        let mut items: Vec<Result<ts::GenerateResponse, Status>> = turn
            .output_ids
            .chunks(3)
            .map(|ids| {
                generated += ids.len() as u32;
                Ok(ts::GenerateResponse {
                    request_id: request_id.clone(),
                    response: Some(GenResp::Chunk(ts::GenerateStreamChunk {
                        token_ids: ids.to_vec(),
                        prompt_tokens: turn.prompt_tokens,
                        completion_tokens: generated,
                        cached_tokens: 0,
                        output_logprobs: None,
                        weight_version: None,
                        index: 0,
                    })),
                })
            })
            .collect();
        if let End::Finish(finish_reason) = turn.end {
            items.push(Ok(ts::GenerateResponse {
                request_id,
                response: Some(GenResp::Complete(ts::GenerateComplete {
                    output_ids: turn.output_ids.clone(),
                    finish_reason: finish_reason.to_string(),
                    prompt_tokens: turn.prompt_tokens,
                    completion_tokens: generated,
                    ..Default::default()
                })),
            }));
        }
        if matches!(turn.end, End::Fails) {
            items.push(Err(Status::internal("the scripted generation fails")));
        }
        Ok(Response::new(Box::pin(stream::iter(items))))
    }
}

/// What one request through the loop left behind.
pub(super) struct Served {
    /// The response object: the plain answer, or the one the stream's
    /// terminal event carries.
    pub(super) response: Value,
    /// The stream's events in order; none in the plain form.
    pub(super) events: Vec<Value>,
    /// The stored object.
    pub(super) stored: Value,
    /// The input the store holds beside it.
    pub(super) stored_input: Value,
    /// The generations the worker answered.
    pub(super) generations: usize,
    /// The tool calls the tool server received.
    pub(super) tool_calls: usize,
    /// Every prompt the chat template rendered, in order.
    pub(super) prompts: Vec<String>,
    /// The stop token ids of every request the worker received, in order.
    pub(super) stop_token_ids: Vec<Vec<u32>>,
}

/// One Responses request, plain or streamed, through a router whose one
/// worker answers `turns` in order, with the mock tool server as the
/// request's MCP tool. Protocol, setup, or storage failures panic and stop
/// the calling table; successful responses are returned for collective checks.
pub(super) async fn serve(turns: &[Turn], stream: bool) -> Served {
    serve_with_input(turns, stream, json!("Hello")).await
}

pub(super) async fn serve_with_input(turns: &[Turn], stream: bool, input: Value) -> Served {
    serve_request(turns, stream, input, &Setup::default()).await
}

/// What a request through the loop sets beside its turns and its input.
#[derive(Clone, Copy)]
pub(super) struct Setup<'a> {
    /// The model the worker serves and the request names.
    pub(super) model: &'a str,
    /// The chat template the tokenizer renders prompts with; the scripted tokenizer's own
    /// where `None`.
    pub(super) template: Option<&'a str>,
    /// The tools the request declares beside the tool server.
    pub(super) tools: &'a [Value],
    /// The parser the request's `X-SMG-Parser` header names; no header where `None`.
    pub(super) parser: Option<&'a str>,
}

impl Default for Setup<'_> {
    fn default() -> Self {
        Self {
            model: MODEL,
            template: None,
            tools: &[],
            parser: None,
        }
    }
}

/// [`serve_with_input`] under `setup`.
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper: failures should panic"
)]
pub(super) async fn serve_request(
    turns: &[Turn],
    stream: bool,
    input: Value,
    setup: &Setup<'_>,
) -> Served {
    let mut mcp = common::mock_mcp_server::MockMCPServer::start()
        .await
        .unwrap();
    let Bed {
        router,
        context,
        generations,
        prompts,
        stop_token_ids,
    } = bed(turns, setup).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let mut tools = vec![json!({
        "type": "mcp", "server_label": "test-tools", "server_url": mcp.url(),
        "require_approval": "never",
    })];
    tools.extend(setup.tools.iter().cloned());
    let request = json!({
        "model": setup.model, "input": input, "stream": stream, "store": true,
        "tools": tools,
    });
    let request = serde_json::from_value(request).unwrap();
    let headers = headers_of(setup);
    let (status, bytes) = timeout(Duration::from_secs(30), async {
        let response = router
            .route_responses(headers.as_ref(), &tenant, request, setup.model)
            .await;
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, bytes)
    })
    .await
    .unwrap();
    mcp.stop().await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let events: Vec<Value> = if stream {
        std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|data| serde_json::from_str::<Value>(data).ok())
            .collect()
    } else {
        Vec::new()
    };
    let response: Value = if stream {
        events
            .iter()
            .find(|event| {
                matches!(
                    event["type"].as_str(),
                    Some("response.completed" | "response.incomplete" | "response.failed")
                )
            })
            .expect("the stream's terminal event")["response"]
            .clone()
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    let stored = context
        .response_storage
        .get_response(&smg_data_connector::ResponseId::from(
            response["id"].as_str().unwrap(),
        ))
        .await
        .unwrap()
        .unwrap();
    let prompts = prompts
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    Served {
        response,
        events,
        stored: stored.raw_response,
        stored_input: stored.input,
        generations: generations.load(Ordering::SeqCst),
        tool_calls: mcp.call_count(),
        prompts,
        stop_token_ids: sent(&stop_token_ids),
    }
}

/// A router with one worker that answers scripted turns in order, and what a case reads of
/// it.
struct Bed {
    router: Box<dyn RouterTrait>,
    context: Arc<AppContext>,
    /// The generations the worker answered.
    generations: Arc<AtomicUsize>,
    /// Every prompt the chat template rendered, in order.
    prompts: Arc<Mutex<Vec<String>>>,
    /// The stop token ids of every request the worker received, in order.
    stop_token_ids: Arc<Mutex<Vec<Vec<u32>>>>,
}

/// What `log` holds now.
fn sent(log: &Mutex<Vec<Vec<u32>>>) -> Vec<Vec<u32>> {
    log.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// The bed of `setup` whose worker answers `turns`.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
async fn bed(turns: &[Turn], setup: &Setup<'_>) -> Bed {
    let generations = Arc::new(AtomicUsize::new(0));
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let stop_token_ids = Arc::new(Mutex::new(Vec::new()));
    let port = serve_engine(
        ScriptedTurns {
            turns: turns.to_vec(),
            generations: Arc::clone(&generations),
            stop_token_ids: Arc::clone(&stop_token_ids),
        }
        .into_server(),
    )
    .await;
    let worker = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(setup.model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let scripted = ScriptedTokenizer::from_chunks(vocabulary())
        .with_eos_tokens(&STOPS)
        .encoding_chunks()
        .recording_prompts(Arc::clone(&prompts));
    let scripted = match setup.template {
        Some(template) => scripted.with_chat_template(template).unwrap(),
        None => scripted,
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(scripted);
    tokenizers
        .load("tokenizer-id", setup.model, "test", || async move {
            Ok(tokenizer)
        })
        .await
        .unwrap();
    let context = common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
    context.worker_registry.register(worker).unwrap();
    let router = RouterFactory::create_router(&context).await.unwrap();
    Bed {
        router,
        context,
        generations,
        prompts,
        stop_token_ids,
    }
}

/// The headers of a request under `setup`: its parser choice, where it names one.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
fn headers_of(setup: &Setup<'_>) -> Option<HeaderMap> {
    setup.parser.map(|parser| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-parser", HeaderValue::from_str(parser).unwrap());
        headers
    })
}

/// What one chat request left behind.
pub(super) struct Chat {
    /// The status of the answer.
    pub(super) status: StatusCode,
    /// The body of the answer.
    pub(super) body: Value,
    /// The generations the worker answered.
    pub(super) generations: usize,
    /// Every prompt the chat template rendered, in order.
    pub(super) prompts: Vec<String>,
    /// The stop token ids of every request the worker received, in order.
    pub(super) stop_token_ids: Vec<Vec<u32>>,
}

/// One plain chat request, `body`, through the router [`serve_request`] builds under `setup`.
/// The answer is returned whatever its status.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
pub(super) async fn serve_chat(turns: &[Turn], body: Value, setup: &Setup<'_>) -> Chat {
    let bed = bed(turns, setup).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let headers = headers_of(setup);
    let request = Arc::new(serde_json::from_value(body).unwrap());
    let response = bed
        .router
        .route_chat(headers.as_ref(), &tenant, request, setup.model);
    answered(&bed, response).await
}

/// One plain Messages request, `body`, through the router [`serve_request`] builds under
/// `setup`, as [`serve_chat`] serves a chat request.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
pub(super) async fn serve_messages(turns: &[Turn], body: Value, setup: &Setup<'_>) -> Chat {
    let bed = bed(turns, setup).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let headers = headers_of(setup);
    let request = Arc::new(serde_json::from_value(body).unwrap());
    let response = bed
        .router
        .route_messages(headers.as_ref(), &tenant, request, setup.model);
    answered(&bed, response).await
}

/// One count request of the Messages route, `body`, through the router [`serve_request`]
/// builds under `setup`: the prompt it counts is the one the Messages route renders.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
pub(super) async fn count_messages(body: Value, setup: &Setup<'_>) -> Chat {
    let bed = bed(&[], setup).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let headers = headers_of(setup);
    let request = serde_json::from_value(body).unwrap();
    let response =
        bed.router
            .route_messages_count_tokens(headers.as_ref(), &tenant, request, setup.model);
    answered(&bed, response).await
}

/// The answer of `response`, a request to `bed`'s router, whatever its status.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
async fn answered(
    bed: &Bed,
    response: impl std::future::Future<Output = axum::response::Response>,
) -> Chat {
    let (status, bytes) = timeout(Duration::from_secs(30), async {
        let response = response.await;
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, bytes)
    })
    .await
    .unwrap();
    let prompts = bed
        .prompts
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    Chat {
        status,
        body: serde_json::from_slice(&bytes).unwrap(),
        generations: bed.generations.load(Ordering::SeqCst),
        prompts,
        stop_token_ids: sent(&bed.stop_token_ids),
    }
}
