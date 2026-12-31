//! Cache-aware routing affinity for requests sharing a tool catalog.
//!
//! When requests share a large `tools` array (without a system prompt) and
//! vary in a short user message, the tool definitions form the shared KV-cache
//! prefix. `routing_text` must lead with `tools` across Chat, Responses and
//! Messages so `CacheAwarePolicy` keeps them on the same worker instead of
//! spilling onto other workers on every turn.

use std::sync::Arc;

use openai_protocol::{
    chat::ChatCompletionRequest, common::GenerationRequest, messages::CreateMessageRequest,
    responses::ResponsesRequest, worker::HealthCheckConfig,
};
use serde_json::{json, Value};
use smg::{
    policies::{CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, SelectWorkerInfo},
    routers::grpc::backend_client::BasicWorkerBuilder,
};
use smg_worker::identity::basic::{Worker, WorkerType};

fn workers() -> Vec<Arc<dyn Worker>> {
    ["http://p1:8000", "http://p2:8000"]
        .iter()
        .map(|url| {
            Arc::new(
                BasicWorkerBuilder::new(*url)
                    .worker_type(WorkerType::Prefill)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect()
}

fn policy() -> CacheAwarePolicy {
    CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_threshold: 0.3,
        ..Default::default()
    })
}

fn route(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    req: &impl GenerationRequest,
) -> Option<usize> {
    let text = req.routing_text();
    policy.select_worker(
        workers,
        &SelectWorkerInfo {
            request_text: Some(&text),
            ..Default::default()
        },
    )
}

fn chat_tools(tag: &str) -> Vec<Value> {
    (0..12)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("inspect_module_{i:02}"),
                    "description": format!("[{tag}] Inspect cache shard, route table, health probe and rate limit state for module {i:02}."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "module": {"type": "string", "description": format!("module id {i:02}")},
                            "region": {"type": "string", "description": "region code"}
                        },
                        "required": ["module"]
                    }
                }
            })
        })
        .collect()
}

fn responses_tools(tag: &str) -> Vec<Value> {
    (0..12)
        .map(|i| {
            json!({
                "type": "function",
                "name": format!("inspect_module_{i:02}"),
                "description": format!("[{tag}] Inspect cache shard, route table, health probe and rate limit state for module {i:02}."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "module": {"type": "string", "description": format!("module id {i:02}")},
                        "region": {"type": "string", "description": "region code"}
                    },
                    "required": ["module"]
                }
            })
        })
        .collect()
}

fn messages_tools(tag: &str) -> Vec<Value> {
    (0..12)
        .map(|i| {
            json!({
                "name": format!("inspect_module_{i:02}"),
                "description": format!("[{tag}] Inspect cache shard, route table, health probe and rate limit state for module {i:02}."),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "module": {"type": "string", "description": format!("module id {i:02}")},
                        "region": {"type": "string", "description": "region code"}
                    },
                    "required": ["module"]
                }
            })
        })
        .collect()
}

#[test]
fn shared_tools_keep_affinity_across_chat_responses_and_messages() {
    // Chat
    {
        let policy = policy();
        let workers = workers();
        policy.init_workers(&workers);
        workers[0].increment_load();

        let t1: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": chat_tools("A"),
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "turn 1 alpha"}]
        }))
        .unwrap();
        let t2: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": chat_tools("A"),
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "completely different turn 2 beta"}]
        }))
        .unwrap();
        let other: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": chat_tools("B"),
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "turn 1 alpha"}]
        }))
        .unwrap();

        assert_eq!(route(&policy, &workers, &t1), Some(1));
        workers[1].increment_load();
        workers[1].increment_load();
        assert_eq!(route(&policy, &workers, &t2), Some(1));
        assert_eq!(route(&policy, &workers, &other), Some(0));
    }

    // Responses
    {
        let policy = policy();
        let workers = workers();
        policy.init_workers(&workers);
        workers[0].increment_load();

        let t1: ResponsesRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": responses_tools("A"),
            "tool_choice": "none",
            "input": "turn 1 alpha"
        }))
        .unwrap();
        let t2: ResponsesRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": responses_tools("A"),
            "tool_choice": "none",
            "input": "completely different turn 2 beta"
        }))
        .unwrap();
        let other: ResponsesRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": responses_tools("B"),
            "tool_choice": "none",
            "input": "turn 1 alpha"
        }))
        .unwrap();

        assert_eq!(route(&policy, &workers, &t1), Some(1));
        workers[1].increment_load();
        workers[1].increment_load();
        assert_eq!(route(&policy, &workers, &t2), Some(1));
        assert_eq!(route(&policy, &workers, &other), Some(0));
    }

    // Messages
    {
        let policy = policy();
        let workers = workers();
        policy.init_workers(&workers);
        workers[0].increment_load();

        let t1: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 32,
            "tools": messages_tools("A"),
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "turn 1 alpha"}]
        }))
        .unwrap();
        let t2: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 32,
            "tools": messages_tools("A"),
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "completely different turn 2 beta"}]
        }))
        .unwrap();
        let other: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 32,
            "tools": messages_tools("B"),
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "turn 1 alpha"}]
        }))
        .unwrap();

        assert_eq!(route(&policy, &workers, &t1), Some(1));
        workers[1].increment_load();
        workers[1].increment_load();
        assert_eq!(route(&policy, &workers, &t2), Some(1));
        assert_eq!(route(&policy, &workers, &other), Some(0));
    }
}
