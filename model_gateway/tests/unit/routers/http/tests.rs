use serde_json::json;

use super::*;

#[test]
fn set_request_model_replaces_an_existing_model_field() {
    let mut body = json!({"model": "GLM-5.2-Coding", "stream": false});
    set_request_model(&mut body, "GLM-5.2");
    assert_eq!(body, json!({"model": "GLM-5.2", "stream": false}));
}

#[test]
fn set_request_model_leaves_a_body_without_the_field_untouched() {
    let mut body = json!({"text": "Hello"});
    set_request_model(&mut body, "GLM-5.2");
    assert_eq!(body, json!({"text": "Hello"}));
}

#[test]
fn upstream_profile_reads_the_model_the_request_reaches() {
    const DEEPSEEK: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
    // A card alias, opaque or OpenAI-looking, reads as the model it serves.
    assert_eq!(
        upstream_profile("fast", Some(DEEPSEEK)),
        ProviderProfile::DeepSeek
    );
    assert_eq!(
        upstream_profile("gpt-4o", Some(DEEPSEEK)),
        ProviderProfile::DeepSeek
    );
    // A vendor-named alias of a model whose own name selects no profile
    // keeps the alias's.
    assert_eq!(
        upstream_profile("deepseek-v4-pro", Some("/models/DeepSeek-V4-Pro-FP8")),
        ProviderProfile::DeepSeek
    );
    // A name that is no alias reads as itself.
    assert_eq!(upstream_profile(DEEPSEEK, None), ProviderProfile::DeepSeek);
    assert_eq!(upstream_profile("gpt-5.4", None), ProviderProfile::OpenAi);
}
