//! Classify over gRPC workers: a classify request on the regular route
//! reaches the mock engine as the embed call of its wire, and the answer has
//! the label and the probabilities the gateway reads from the vector that
//! engine gives the input's ids, with their count as the prompt tokens. Run
//! against the mock engine on each wire that serves `Embed`.

use std::time::Duration;

use common::grpc_harness::{
    build_grpc_router, grpc_router_config, grpc_workers, serve_mock_worker_with,
};
use mock_worker::config::{Config, SchedulerWire};
use openai_protocol::classify::ClassifyResponse;
use serde_json::json;
use smg::{middleware::TenantRequestMeta, tenant::TenantKey};
use smg_worker::identity::basic::{RuntimeType, WorkerType};

use super::read;
use crate::common;

const MODEL: &str = "classify-grpc-test-model";

/// Nine tokens of the mock tokenizer's vocabulary, one id each: 1, 2, 3, 4, 7,
/// 8, 9, 6, 1. The mock engine's vector for them is the first eight, each
/// over 1024, and the gateway reads it as the logits of eight classes. The
/// eight ids differ, so no two classes share a probability.
const INPUT: &str = "Hello world test token system user assistant . Hello";

/// The softmax of those logits. The seventh is the highest: its id is 9.
const PROBS: [f32; 8] = [
    0.124_512_225,
    0.124_633_88,
    0.124_755_64,
    0.124_877_54,
    0.125_243_93,
    0.125_366_3,
    0.125_488_79,
    0.125_121_68,
];

/// The worker's model card names no class, so the highest reads by its index.
const LABEL: &str = "LABEL_6";

/// The count of all the ids, the ninth among them.
const PROMPT_TOKENS: u32 = 9;

#[tokio::test]
async fn a_classify_answer_has_the_class_of_the_mock_engines_vector_on_each_wire() {
    let tenant = TenantRequestMeta::new(TenantKey::new("classify-grpc-test-tenant"));
    for (wire, runtime) in [
        (SchedulerWire::Vllm, RuntimeType::Vllm),
        (SchedulerWire::Sglang, RuntimeType::Sglang),
    ] {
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
        let config = grpc_router_config()
            .regular_mode(vec![])
            .round_robin_policy()
            .build_unchecked();
        let workers = grpc_workers(&[(port, WorkerType::Regular)], runtime, MODEL);
        let router = build_grpc_router(config, MODEL, workers).await;
        let request = serde_json::from_value(json!({"model": MODEL, "input": INPUT})).unwrap();
        let body = read(router.route_classify(None, &tenant, request, MODEL)).await;
        let answer: ClassifyResponse = serde_json::from_str(&body).unwrap();
        let [class] = answer.data.as_slice() else {
            panic!("{wire:?}: one class is wanted: {body}");
        };
        assert_eq!(
            (class.label.as_str(), class.num_classes, class.probs.len()),
            (LABEL, 8, PROBS.len()),
            "{wire:?}: {body}"
        );
        for (got, want) in class.probs.iter().zip(PROBS) {
            assert!((got - want).abs() < 1e-6, "{wire:?}: {body}");
        }
        assert_eq!(
            answer.usage.prompt_tokens, PROMPT_TOKENS,
            "{wire:?}: {body}"
        );
    }
}
