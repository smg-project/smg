//! Chat Completions logprobs over a real gRPC worker connection: a unary
//! response's `logprobs.content` has one entry per generated token, as the
//! engine's own server returns them, and the stream carries the same entries
//! chunk by chunk, each on the chunk's delta or on an empty delta when the
//! chunk's text made none.

use std::{sync::Arc, time::Duration};

use axum::body::to_bytes;
use llm_tokenizer::{traits::Tokenizer, TokenizerRegistry};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::{json, Value};
use smg::{
    config::{RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory, RouterTrait},
    tenant::TenantKey,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::{net::TcpListener, task::JoinHandle, time::timeout};

use crate::{common, scripted_tokenizer, scripted_worker};

const MODEL: &str = "chat-logprobs-model";

/// The model's output, one chunk per token; the worker sends one more token
/// that decodes to nothing, like an EOS token.
const CHUNKS: &[&str] = &[
    "<think>", "check", " the", " map", "</think>", "Hello", " my", " friend", ".",
];

/// A model of the channel format, which the gateway reads by its name: the
/// thought on the analysis channel, the answer on the final one.
const CHANNEL_MODEL: &str = "gpt-oss-logprobs-model";

/// Its output, one chunk per token, the markers included; the worker sends
/// one more token that decodes to nothing, like an EOS token.
const CHANNEL_CHUNKS: &[&str] = &[
    "<|channel|>",
    "analysis",
    "<|message|>",
    "check",
    " the",
    " map",
    "<|end|>",
    "<|start|>",
    "assistant",
    "<|channel|>",
    "final",
    "<|message|>",
    "Hello",
    " my",
    " friend",
    ".",
];

/// A model the worker serves: its name, its output and the reasoning parser
/// the gateway is started with (the one its name marks where `None`).
struct Served {
    model: &'static str,
    chunks: &'static [&'static str],
    reasoning_parser: Option<&'static str>,
}

const THINK_TAGS: Served = Served {
    model: MODEL,
    chunks: CHUNKS,
    reasoning_parser: Some("qwen3"),
};

const CHANNELS: Served = Served {
    model: CHANNEL_MODEL,
    chunks: CHANNEL_CHUNKS,
    reasoning_parser: None,
};

/// A router over one in-process TokenSpeed worker that serves `served`, and
/// that worker's task, for the caller to abort after its request.
#[expect(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "test helper: failures should panic; the in-process worker is aborted after the request"
)]
async fn served_router(served: &Served) -> (Box<dyn RouterTrait>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(
        scripted_worker::ScriptedWorker {
            output_tokens: u32::try_from(served.chunks.len() + 1).unwrap(),
            finish_reasons: vec!["stop"],
            generation: Default::default(),
            requests: Default::default(),
        }
        .serve(listener),
    );
    let worker = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(served.model))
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
    config.reasoning_parser = served.reasoning_parser.map(Into::into);
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(scripted_tokenizer::ScriptedTokenizer::from_chunks(
            served
                .chunks
                .iter()
                .map(|chunk| chunk.to_string())
                .collect(),
        ));
    tokenizers
        .load("tokenizer-id", served.model, "test", || async move {
            Ok(tokenizer)
        })
        .await
        .unwrap();
    let context = common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
    context.worker_registry.register(worker).unwrap();
    (
        RouterFactory::create_router(&context).await.unwrap(),
        server,
    )
}

/// The `(token, logprob)` pairs of a chat response: a unary response's
/// `logprobs.content`, or the logprobs of a stream's chunks, in order.
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper: failures should panic"
)]
async fn chat_logprobs(served: &Served, stream: bool) -> Vec<(String, f64)> {
    let (router, server) = served_router(served).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request = serde_json::from_value(json!({
        "model": served.model, "max_tokens": 16, "stream": stream, "logprobs": true,
        "messages": [{"role": "user", "content": "Hello"}],
    }))
    .unwrap();
    let bytes = timeout(Duration::from_secs(30), async {
        let response = router
            .route_chat(None, &tenant, Arc::new(request), served.model)
            .await;
        to_bytes(response.into_body(), 1024 * 1024).await.unwrap()
    })
    .await
    .expect("chat response should finish");
    server.abort();
    let body = std::str::from_utf8(&bytes).unwrap();
    let items = |logprobs: &Value| -> Vec<(String, f64)> {
        logprobs["content"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|item| {
                let token = item["token"].as_str().unwrap().to_string();
                (token, item["logprob"].as_f64().unwrap())
            })
            .collect()
    };
    if !stream {
        let response: Value = serde_json::from_str(body).unwrap();
        let message = &response["choices"][0]["message"];
        assert_eq!(message["content"], "Hello my friend.", "{response}");
        assert_eq!(message["reasoning_content"], "check the map", "{response}");
        return items(&response["choices"][0]["logprobs"]);
    }
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<Value>(data).unwrap())
        .filter_map(|event| event["choices"].get(0).cloned())
        .flat_map(|choice| items(&choice["logprobs"]))
        .collect()
}

/// The `(token, logprob)` pairs the worker generates for `chunks`: token
/// `100 + i` (chunk `i`) reports logprob `-(i + 1)`; the last token decodes
/// to nothing, like an EOS token.
fn every_token(chunks: &[&str]) -> Vec<(String, f64)> {
    chunks
        .iter()
        .chain(std::iter::once(&""))
        .enumerate()
        .map(|(i, token)| (token.to_string(), -((i + 1) as f64)))
        .collect()
}

/// A unary response's logprobs have one entry per generated token, as the
/// engine's own server returns them: the reasoning and its delimiters, the
/// content and the EOS token, in order; the stream carries the same entries
/// (the opener's, the closer's and the EOS token's on empty deltas, since
/// their chunks made no text delta).
#[tokio::test]
async fn unary_and_streamed_logprobs_cover_every_generated_token() {
    let every_token = every_token(CHUNKS);
    assert_eq!(chat_logprobs(&THINK_TAGS, false).await, every_token);
    assert_eq!(chat_logprobs(&THINK_TAGS, true).await, every_token);
}

/// The same for a model of the channel format, read by its name: the logprob
/// of every generated token reaches the client once, the channel markers and
/// the thought included, unary and streamed (the markers' on empty deltas).
#[tokio::test]
async fn a_channel_format_models_logprobs_cover_every_generated_token() {
    let every_token = every_token(CHANNEL_CHUNKS);
    assert_eq!(chat_logprobs(&CHANNELS, false).await, every_token);
    assert_eq!(chat_logprobs(&CHANNELS, true).await, every_token);
}

/// A Responses request that names `message.output_text.logprobs` gets the
/// scores of the answer's own tokens, each with the alternatives it asked
/// for; the reasoning and the EOS token stay out of the list.
#[tokio::test]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test: failures should panic"
)]
async fn a_responses_request_gets_the_scores_of_its_answer() {
    let (router, server) = served_router(&THINK_TAGS).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request = serde_json::from_value(json!({
        "model": MODEL, "input": "Hello", "store": false, "max_output_tokens": 16,
        "include": ["message.output_text.logprobs"], "top_logprobs": 1
    }))
    .unwrap();
    let bytes = timeout(Duration::from_secs(30), async {
        let response = router.route_responses(None, &tenant, request, MODEL).await;
        to_bytes(response.into_body(), 1024 * 1024).await.unwrap()
    })
    .await
    .expect("responses response should finish");
    server.abort();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let part = &body["output"][1]["content"][0];
    assert_eq!(part["text"], "Hello my friend.", "{body}");
    let answer = every_token(CHUNKS)
        .into_iter()
        .skip(5)
        .take(4)
        .map(|(token, logprob)| {
            let bytes = token.as_bytes().to_vec();
            let entry = json!({"token": token, "logprob": logprob, "bytes": bytes});
            let mut row = entry.clone();
            row["top_logprobs"] = json!([entry]);
            row
        })
        .collect::<Vec<_>>();
    assert_eq!(part["logprobs"], json!(answer), "{body}");
}
