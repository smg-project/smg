//! Embeddings over gRPC workers: an embeddings request on the regular route
//! reaches the mock engine as the ids the gateway encoded its input into, and
//! the answer has the vector that engine gives those ids and their count
//! as the prompt tokens. Run against the mock engine on each wire that serves
//! `Embed`.

use mock_worker::config::SchedulerWire;
use openai_protocol::embedding::{Embedding, EmbeddingResponse};
use serde_json::json;
use smg::{middleware::TenantRequestMeta, tenant::TenantKey};
use smg_worker::identity::basic::RuntimeType;

use super::{read, router_over_mock_worker};

const MODEL: &str = "embeddings-grpc-test-model";

/// Nine words of the mock tokenizer's vocabulary, one id each: 1, 2, 3, 4, 7,
/// 8, 9, 2, 1. One id more than the mock engine's vector has dimensions.
const INPUT: &str = "Hello world test token system user assistant world Hello";

/// The mock engine's vector for those ids: the first eight, each over 1024.
const VECTOR: [f32; 8] = [
    1.0 / 1024.0,
    2.0 / 1024.0,
    3.0 / 1024.0,
    4.0 / 1024.0,
    7.0 / 1024.0,
    8.0 / 1024.0,
    9.0 / 1024.0,
    2.0 / 1024.0,
];

/// The count of all the ids, the ninth among them.
const PROMPT_TOKENS: u32 = 9;

#[tokio::test]
async fn an_embeddings_answer_has_the_vector_of_the_mock_engine_on_each_wire() {
    let tenant = TenantRequestMeta::new(TenantKey::new("embeddings-grpc-test-tenant"));
    for (wire, runtime) in [
        (SchedulerWire::Vllm, RuntimeType::Vllm),
        (SchedulerWire::Sglang, RuntimeType::Sglang),
    ] {
        let router = router_over_mock_worker(wire, runtime, MODEL).await;
        let request = serde_json::from_value(json!({"model": MODEL, "input": INPUT})).unwrap();
        let answer = read(router.route_embeddings(None, &tenant, request, MODEL)).await;
        let case = format!("{wire:?}: {answer}");
        let answer: EmbeddingResponse = serde_json::from_str(&answer).unwrap();
        let vectors: Vec<Embedding> = answer.data.into_iter().map(|item| item.embedding).collect();
        assert_eq!(vectors, [Embedding::Floats(VECTOR.to_vec())], "{case}");
        assert_eq!(answer.usage.prompt_tokens, PROMPT_TOKENS, "{case}");
    }
}
