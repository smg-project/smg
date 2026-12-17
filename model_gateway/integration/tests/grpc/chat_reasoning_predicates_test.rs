//! The chat arming predicates are part of the published crate's API.
#![expect(
    clippy::expect_used,
    reason = "a test: a failed step panics with its message"
)]

use llm_tokenizer::MockTokenizer;
use openai_protocol::chat::ChatCompletionRequest;
use smg::routers::grpc::utils::{
    chat_reasoning_starts_in_prefill, chat_reasoning_starts_in_rendered_prefill,
};

fn chat(add_generation_prompt: bool) -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "q"}],
        "add_generation_prompt": add_generation_prompt,
    }))
    .expect("chat request")
}

#[test]
fn a_dependent_crate_arms_the_parser_only_after_a_generation_header() {
    let tokenizer = MockTokenizer::new().with_think_in_prefill(true);
    assert!(chat_reasoning_starts_in_prefill(&chat(true), &tokenizer));
    assert!(!chat_reasoning_starts_in_prefill(&chat(false), &tokenizer));
    assert!(chat_reasoning_starts_in_rendered_prefill(
        &chat(false),
        true,
        false,
        &tokenizer
    ));
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &chat(true),
        false,
        false,
        &tokenizer
    ));
}
