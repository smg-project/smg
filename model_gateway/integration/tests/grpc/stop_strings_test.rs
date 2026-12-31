//! A request's stop strings through the gateway and the mock worker: streamed, a stop the model
//! only mentions while it thinks is passed over, and a stop inside a tool call cuts the call.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: a failed step panics with its message"
)]

use std::{sync::Arc, time::Duration};

use llm_tokenizer::traits::Tokenizer;
use mock_worker::config::{Config, SchedulerWire};
use openai_protocol::{
    chat::ChatCompletionRequest, messages::CreateMessageRequest, validated::Normalizable,
};
use serde_json::{json, Value};
use smg::{middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey};
use smg_grpc_client::{SglangSchedulerClient, VllmEngineClient};
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use validator::Validate;

use super::{events, read};
use crate::{
    common::grpc_harness::{
        grpc_router, grpc_router_config, grpc_test_context_with_tokenizer, grpc_workers,
        serve_mock_worker_with,
    },
    scripted_tokenizer::ScriptedTokenizer,
};

const MODEL: &str = "Qwen/Qwen3-30B-A3B";
const STOP: &str = "STOP";

const THOUGHT: &str = "<think>weigh the STOP sign</think>Hello STOP and more";
const CALL: &str =
    "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"city\": \"Paris STOP rest\"}}\n</tool_call>";
/// A call's argument is the thought's opener, and the stop follows the call.
const QUOTED: &str =
    "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"city\": \"<think>\"}}\n</tool_call>\nHello STOP and more";
const OUTPUTS: [&str; 3] = [THOUGHT, CALL, QUOTED];

/// One token each, as a model's vocabulary has them; other text is four characters a token.
const MARKERS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

fn pieces(output: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut rest = output;
    while !rest.is_empty() {
        let len = match MARKERS.iter().find(|marker| rest.starts_with(**marker)) {
            Some(marker) => marker.len(),
            None => {
                let marker = MARKERS
                    .iter()
                    .filter_map(|marker| rest.find(marker))
                    .min()
                    .unwrap_or(rest.len());
                rest.char_indices()
                    .nth(4)
                    .map_or(marker, |(at, _)| at.min(marker))
            }
        };
        pieces.push(rest[..len].to_string());
        rest = &rest[len..];
    }
    pieces
}

struct Gateway {
    router: Box<dyn RouterTrait>,
    worker: String,
    vocabulary: Vec<String>,
}

impl Gateway {
    async fn over(wire: SchedulerWire, runtime: RuntimeType) -> Self {
        let mut vocabulary: Vec<String> = Vec::new();
        for piece in OUTPUTS.iter().flat_map(|output| pieces(output)) {
            if !vocabulary.contains(&piece) {
                vocabulary.push(piece);
            }
        }
        let port = serve_mock_worker_with(|port| Config {
            http_count: 0,
            grpc_base_port: port,
            grpc_count: 1,
            grpc_wire: wire,
            model_id: MODEL.to_string(),
            tokenizer_path: MODEL.to_string(),
            gen_delay: Duration::ZERO,
            realistic: false,
            ..Config::default()
        })
        .await;
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(
            ScriptedTokenizer::from_chunks(vocabulary.clone())
                .with_prompt_tail("<|im_start|>assistant\n"),
        );
        let config = grpc_router_config()
            .regular_mode(vec![])
            .round_robin_policy()
            .build_unchecked();
        let context = grpc_test_context_with_tokenizer(config, MODEL, tokenizer).await;
        let workers = grpc_workers(&[(port, WorkerType::Regular)], runtime, MODEL);
        let router = grpc_router(&context, workers).await;
        let endpoint = format!("http://127.0.0.1:{port}");
        // Server startup clears any script left under a reused port, so wait for
        // this worker to answer an RPC before enqueueing answers.
        tokio::time::timeout(Duration::from_secs(10), async {
            match wire {
                SchedulerWire::Vllm => {
                    VllmEngineClient::connect(&endpoint)
                        .await
                        .expect("connect to the mock vLLM worker")
                        .get_model_info()
                        .await
                        .expect("the mock vLLM worker answers");
                }
                SchedulerWire::Sglang => {
                    SglangSchedulerClient::connect(&endpoint)
                        .await
                        .expect("connect to the mock SGLang worker")
                        .get_model_info()
                        .await
                        .expect("the mock SGLang worker answers");
                }
                other => panic!("unexpected wire: {other:?}"),
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "timed out waiting for mock {wire:?} worker at {endpoint} to answer get_model_info"
            )
        });
        let worker = format!("grpc:{port}");
        Self {
            router,
            worker,
            vocabulary,
        }
    }

    fn script(&self, output: &str) {
        let ids: Vec<u32> = pieces(output)
            .iter()
            .map(|piece| {
                let at = self.vocabulary.iter().position(|known| known == piece);
                100 + u32::try_from(at.expect("a known piece")).unwrap()
            })
            .collect();
        let answer = mock_worker::script::Answer::parse(&json!({
            "output_ids": ids,
            "finish_reason": "stop",
        }))
        .expect("an answer");
        mock_worker::script::enqueue(&self.worker, vec![answer])
            .expect("the worker takes the script");
    }
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("test-tenant"))
}

#[derive(Debug, Default, PartialEq)]
struct Reply {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    finish: String,
    matched_stop: Value,
}

async fn chat(gateway: &Gateway, stream: bool, tools: bool) -> Reply {
    let mut body = json!({
        "model": MODEL,
        "max_tokens": 256,
        "stream": stream,
        "separate_reasoning": true,
        "stop": [STOP],
        "messages": [{"role": "user", "content": "hi"}]
    });
    if tools {
        body["tools"] = json!([{"type": "function", "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }}]);
    }
    let mut request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    request.normalize();
    request.validate().expect("the gateway accepts the request");
    let body = read(
        gateway
            .router
            .route_chat(None, &tenant(), Arc::new(request), MODEL),
    )
    .await;
    let mut reply = Reply::default();
    if !stream {
        let response: Value = serde_json::from_str(&body).unwrap();
        let choice = &response["choices"][0];
        let message = &choice["message"];
        reply.reasoning = message["reasoning_content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        reply.content = message["content"].as_str().unwrap_or("").to_string();
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            reply.calls.push((
                call["function"]["name"].as_str().unwrap().to_string(),
                call["function"]["arguments"].as_str().unwrap().to_string(),
            ));
        }
        reply.finish = choice["finish_reason"].as_str().unwrap().to_string();
        reply.matched_stop = choice["matched_stop"].clone();
        return reply;
    }
    for choice in events(&body)
        .iter()
        .filter_map(|event| event["choices"].get(0))
    {
        let delta = &choice["delta"];
        reply
            .reasoning
            .push_str(delta["reasoning_content"].as_str().unwrap_or(""));
        reply
            .content
            .push_str(delta["content"].as_str().unwrap_or(""));
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let index = call["index"].as_u64().unwrap() as usize;
            if let Some(name) = call["function"]["name"].as_str() {
                assert_eq!(index, reply.calls.len(), "one name a call, in order");
                reply.calls.push((name.to_string(), String::new()));
            }
            reply.calls[index]
                .1
                .push_str(call["function"]["arguments"].as_str().unwrap_or(""));
        }
        if let Some(finish) = choice["finish_reason"].as_str() {
            assert!(reply.finish.is_empty(), "a single finish reason");
            reply.finish = finish.to_string();
            reply.matched_stop = choice["matched_stop"].clone();
        }
    }
    reply
}

#[derive(Debug, Default, PartialEq)]
struct Message {
    thinking: String,
    text: String,
    stop_reason: Value,
    stop_sequence: Value,
}

async fn message(gateway: &Gateway, stream: bool) -> Message {
    let mut request: CreateMessageRequest = serde_json::from_value(json!({
        "model": MODEL,
        "max_tokens": 4096,
        "stream": stream,
        "stop_sequences": [STOP],
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    request.normalize();
    request.validate().expect("the gateway accepts the request");
    let body = read(
        gateway
            .router
            .route_messages(None, &tenant(), Arc::new(request), MODEL),
    )
    .await;
    let mut message = Message::default();
    if !stream {
        let response: Value = serde_json::from_str(&body).unwrap();
        for block in response["content"].as_array().into_iter().flatten() {
            message
                .thinking
                .push_str(block["thinking"].as_str().unwrap_or(""));
            message.text.push_str(block["text"].as_str().unwrap_or(""));
        }
        message.stop_reason = response["stop_reason"].clone();
        message.stop_sequence = response["stop_sequence"].clone();
        return message;
    }
    for event in events(&body) {
        let delta = &event["delta"];
        message
            .thinking
            .push_str(delta["thinking"].as_str().unwrap_or(""));
        message.text.push_str(delta["text"].as_str().unwrap_or(""));
        if event["type"] == "message_delta" {
            message.stop_reason = delta["stop_reason"].clone();
            message.stop_sequence = delta["stop_sequence"].clone();
        }
    }
    message
}

const WIRES: [(SchedulerWire, RuntimeType); 2] = [
    (SchedulerWire::Vllm, RuntimeType::Vllm),
    (SchedulerWire::Sglang, RuntimeType::Sglang),
];

fn stopped(reasoning: &str, content: &str) -> Reply {
    Reply {
        reasoning: reasoning.to_string(),
        content: content.to_string(),
        calls: Vec::new(),
        finish: "stop".to_string(),
        matched_stop: json!(STOP),
    }
}

fn called(arguments: &str, content: &str) -> Reply {
    Reply {
        reasoning: String::new(),
        content: content.to_string(),
        calls: vec![("lookup".to_string(), arguments.to_string())],
        finish: "tool_calls".to_string(),
        matched_stop: json!(STOP),
    }
}

/// A whole reply has no such rest: its stop still falls in the thought.
#[tokio::test]
async fn a_streamed_chat_passes_over_the_stop_in_its_thought_and_stops_in_its_answer() {
    for (wire, runtime) in WIRES {
        let gateway = Gateway::over(wire, runtime).await;
        gateway.script(THOUGHT);
        assert_eq!(
            chat(&gateway, true, false).await,
            stopped("weigh the STOP sign", "Hello "),
            "{wire:?}, streamed"
        );
        gateway.script(THOUGHT);
        assert_eq!(
            chat(&gateway, false, false).await,
            stopped("weigh the ", ""),
            "{wire:?}, whole"
        );
    }
}

#[tokio::test]
async fn a_streamed_message_passes_over_the_stop_in_its_thought_and_stops_in_its_answer() {
    let stopped = |thinking: &str, text: &str| Message {
        thinking: thinking.to_string(),
        text: text.to_string(),
        stop_reason: json!("stop_sequence"),
        stop_sequence: json!(STOP),
    };
    for (wire, runtime) in WIRES {
        let gateway = Gateway::over(wire, runtime).await;
        gateway.script(THOUGHT);
        assert_eq!(
            message(&gateway, true).await,
            stopped("weigh the STOP sign", "Hello "),
            "{wire:?}, streamed"
        );
        gateway.script(THOUGHT);
        assert_eq!(
            message(&gateway, false).await,
            stopped("weigh the ", ""),
            "{wire:?}, whole"
        );
    }
}

#[tokio::test]
async fn a_stop_inside_a_calls_argument_cuts_the_call() {
    for (wire, runtime) in WIRES {
        let gateway = Gateway::over(wire, runtime).await;
        for stream in [true, false] {
            gateway.script(CALL);
            assert_eq!(
                chat(&gateway, stream, true).await,
                called("{\"city\": \"Paris ", ""),
                "{wire:?}, stream {stream}"
            );
        }
    }
}

#[tokio::test]
async fn a_thoughts_opener_in_a_calls_argument_leaves_the_stop_after_the_call_in_force() {
    for (wire, runtime) in WIRES {
        let gateway = Gateway::over(wire, runtime).await;
        for stream in [true, false] {
            gateway.script(QUOTED);
            assert_eq!(
                chat(&gateway, stream, true).await,
                called("{\"city\": \"<think>\"}", "\nHello "),
                "{wire:?}, stream {stream}"
            );
        }
    }
}
