use openai_protocol::embedding::EmbeddingResponse;
use serde_json::json;

#[test]
fn an_embeddings_usage_without_completion_tokens_parses() {
    let answer: EmbeddingResponse = serde_json::from_value(json!({
        "object": "list",
        "data": [{"object": "embedding", "embedding": [0.5, -0.25], "index": 0}],
        "model": "m",
        "usage": {"prompt_tokens": 3, "total_tokens": 3}
    }))
    .expect("the public API's embeddings answer parses");
    assert_eq!(answer.usage.completion_tokens, 0);
    assert_eq!(
        serde_json::to_value(&answer.usage).unwrap(),
        json!({"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}),
        "a usage is written as before"
    );
}
