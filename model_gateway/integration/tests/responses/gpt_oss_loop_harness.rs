//! One worker serves turns in order. Logs keep prompt render order and stop IDs in request order.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, PoisonError,
    },
    time::Duration,
};

use axum::{body::to_bytes, http::StatusCode};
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

#[derive(Clone, Copy)]
pub(super) enum End {
    /// The terminal frame, with this finish reason.
    Finish(&'static str),
    /// The stream ends before its terminal frame.
    Eof,
    /// The stream fails before its terminal frame.
    Fails,
}

#[derive(Clone)]
pub(super) struct Turn {
    pub(super) output_ids: Vec<u32>,
    pub(super) prompt_tokens: u32,
    pub(super) end: End,
}

/// The scripted tokenizer decodes its vocabulary from this id on.
const FIRST_ID: u32 = 100;

const MARKERS: [&str; 7] = [
    "<|start|>",
    "<|end|>",
    "<|message|>",
    "<|channel|>",
    "<|constrain|>",
    "<|return|>",
    "<|call|>",
];

/// The gateway hides the first of these EOS tokens and ends the turn's text there.
const STOPS: [&str; 2] = ["<|return|>", "<|call|>"];

fn vocabulary() -> Vec<String> {
    MARKERS
        .iter()
        .map(|marker| (*marker).to_string())
        .chain((0..128u8).map(|byte| char::from(byte).to_string()))
        .collect()
}

/// Match `vocabulary` order, with one token per marker or other ASCII character.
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

struct ScriptedTurns {
    turns: Vec<Turn>,
    generations: Arc<AtomicUsize>,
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

pub(super) struct Served {
    /// The plain response or the response from the stream's terminal event.
    pub(super) response: Value,
    /// The stream's events in order; none in the plain form.
    pub(super) events: Vec<Value>,
    pub(super) stored: Value,
    pub(super) stored_input: Value,
    pub(super) generations: usize,
    /// The tool calls the tool server received.
    pub(super) tool_calls: usize,
    pub(super) prompts: Vec<String>,
    pub(super) stop_token_ids: Vec<Vec<u32>>,
}

/// For plain and streamed Responses, setup, protocol or storage failures panic and stop the table.
/// This wrapper supplies `Hello` to the loop with the mock MCP server.
pub(super) async fn serve(turns: &[Turn], stream: bool) -> Served {
    serve_with_input(turns, stream, json!("Hello")).await
}

pub(super) async fn serve_with_input(turns: &[Turn], stream: bool, input: Value) -> Served {
    serve_request(turns, stream, input, &Setup::default()).await
}

#[derive(Clone, Copy)]
pub(super) struct Setup<'a> {
    /// The model the worker serves and the request names.
    pub(super) model: &'a str,
    /// `None` selects the scripted tokenizer's own template.
    pub(super) template: Option<&'a str>,
    /// The tools the request declares beside the tool server.
    pub(super) tools: &'a [Value],
}

impl Default for Setup<'_> {
    fn default() -> Self {
        Self {
            model: MODEL,
            template: None,
            tools: &[],
        }
    }
}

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
    let (status, bytes) = timeout(Duration::from_secs(30), async {
        let response = router
            .route_responses(None, &tenant, request, setup.model)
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

struct Bed {
    router: Box<dyn RouterTrait>,
    context: Arc<AppContext>,
    generations: Arc<AtomicUsize>,
    prompts: Arc<Mutex<Vec<String>>>,
    stop_token_ids: Arc<Mutex<Vec<Vec<u32>>>>,
}

fn sent(log: &Mutex<Vec<Vec<u32>>>) -> Vec<Vec<u32>> {
    log.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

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

/// Plain chat and Messages helpers return JSON answers regardless of HTTP status.
pub(super) struct Chat {
    pub(super) status: StatusCode,
    pub(super) body: Value,
    pub(super) generations: usize,
    pub(super) prompts: Vec<String>,
    pub(super) stop_token_ids: Vec<Vec<u32>>,
}

#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
pub(super) async fn serve_chat(turns: &[Turn], body: Value, setup: &Setup<'_>) -> Chat {
    let bed = bed(turns, setup).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request = Arc::new(serde_json::from_value(body).unwrap());
    let response = bed.router.route_chat(None, &tenant, request, setup.model);
    answered(&bed, response).await
}

#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
pub(super) async fn serve_messages(turns: &[Turn], body: Value, setup: &Setup<'_>) -> Chat {
    let bed = bed(turns, setup).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request = Arc::new(serde_json::from_value(body).unwrap());
    let response = bed
        .router
        .route_messages(None, &tenant, request, setup.model);
    answered(&bed, response).await
}

/// The counted prompt must match the one rendered by the Messages route.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
pub(super) async fn count_messages(body: Value, setup: &Setup<'_>) -> Chat {
    let bed = bed(&[], setup).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request = serde_json::from_value(body).unwrap();
    let response = bed
        .router
        .route_messages_count_tokens(None, &tenant, request, setup.model);
    answered(&bed, response).await
}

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
