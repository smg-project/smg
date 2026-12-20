//! Protocol integration tests: the request and response types of every API surface, their
//! serialization round trips, validation rules and provider profiles.

use openai_protocol::chat::ChatCompletionRequest;
use validator::Validate;

mod chat;
mod completion;
mod decisions;
mod deepseek_profile;
mod embedding;
mod kimi_endless;
mod models;
mod provider_ext;
mod responses;
mod sampling_params;
mod systemone;
mod zai_profile;

/// Every validation error code the request produced, schema-level ones included.
pub(super) fn error_codes(req: &ChatCompletionRequest) -> Vec<String> {
    match req.validate() {
        Ok(()) => Vec::new(),
        Err(errors) => errors
            .field_errors()
            .values()
            .flat_map(|errs| errs.iter().map(|e| e.code.to_string()))
            .collect(),
    }
}

/// Verifies `Validate` + `ValidateArgs<Args = ()>`, multi-field error collection,
/// `skip_on_field_errors`, exact error params, and NaN range parity.
#[test]
fn manual_validate_matches_derive_traits_multi_field_collection_and_skip_semantics() {
    use openai_protocol::{messages::CreateMessageRequest, responses::ResponsesRequest};
    use serde_json::json;
    use validator::ValidateArgs;

    fn assert_both_traits<'v_a, T: Validate + ValidateArgs<'v_a, Args = ()>>(req: &T) {
        assert_eq!(req.validate(), req.validate_with_args(()));
    }

    // ChatCompletionRequest: multi-field collection skips schema ("__all__"); clean fields run schema.
    let mut chat_multi: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [],
        "temperature": 3.0,
        "n": 0,
        "top_p": 0.0,
        "logprobs": false,
        "top_logprobs": 1
    }))
    .expect("chat deserializes");
    assert_both_traits(&chat_multi);
    let chat_errs = chat_multi.validate().expect_err("multi-field must fail");
    let fields = chat_errs.field_errors();
    for key in ["messages", "temperature", "n", "top_p"] {
        assert!(fields.contains_key(key), "missing {key}: {fields:?}");
    }
    assert!(
        !fields.contains_key("__all__"),
        "schema check must skip when field errors exist: {fields:?}"
    );
    let temp_err = &fields["temperature"][0];
    assert_eq!(temp_err.code, "range");
    assert_eq!(temp_err.params["min"], json!(0.0));
    assert_eq!(temp_err.params["max"], json!(2.0));
    assert_eq!(temp_err.params["value"], json!(3.0));
    assert!(fields["top_p"][0].params.contains_key("value"));

    let chat_schema: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": false,
        "top_logprobs": 1
    }))
    .expect("chat schema case");
    assert_both_traits(&chat_schema);
    assert!(chat_schema
        .validate()
        .expect_err("schema error")
        .field_errors()
        .contains_key("__all__"));

    // NaN on f32 range matches validator's ValidateRange (neither < min nor > max).
    chat_multi = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("valid chat");
    chat_multi.temperature = Some(f32::NAN);
    assert!(chat_multi.validate().is_ok());

    // CreateMessageRequest: both empty fields collected together; schema skipped on field errors.
    let msg_multi: CreateMessageRequest = serde_json::from_value(json!({
        "model": "",
        "max_tokens": 16,
        "messages": [],
        "temperature": 9.0
    }))
    .expect("msg deserializes");
    assert_both_traits(&msg_multi);
    let msg_errs = msg_multi.validate().expect_err("empty fields must fail");
    let msg_fields = msg_errs.field_errors();
    assert!(msg_fields.contains_key("model") && msg_fields.contains_key("messages"));
    assert!(!msg_fields.contains_key("__all__"));
    assert_eq!(msg_fields["model"][0].code, "length");
    assert_eq!(msg_fields["model"][0].params["min"], json!(1));
    assert_eq!(msg_fields["model"][0].params["value"], json!(""));
    assert_eq!(
        msg_fields["model"][0].message.as_deref(),
        Some("model field is required and cannot be empty")
    );
    let msg_schema: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 9.0
    }))
    .expect("msg schema case");
    assert_both_traits(&msg_schema);
    assert!(msg_schema
        .validate()
        .expect_err("schema error")
        .field_errors()
        .contains_key("__all__"));

    // ResponsesRequest: multi-field collection (including non-Option min_p/top_k) skips schema.
    let resp_multi: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "",
        "max_output_tokens": 0,
        "temperature": 3.0,
        "min_p": 2.0,
        "top_k": 0,
        "conversation": "conv_1",
        "previous_response_id": "resp_1"
    }))
    .expect("resp deserializes");
    assert_both_traits(&resp_multi);
    let resp_errs = resp_multi.validate().expect_err("multi-field must fail");
    let resp_fields = resp_errs.field_errors();
    for key in [
        "input",
        "max_output_tokens",
        "temperature",
        "min_p",
        "top_k",
    ] {
        assert!(
            resp_fields.contains_key(key),
            "missing {key}: {resp_fields:?}"
        );
    }
    assert_eq!(resp_fields["input"][0].code.as_ref(), "input_text_empty");
    assert_eq!(
        resp_fields["input"][0].params.get("value"),
        Some(&json!(""))
    );
    assert!(!resp_fields.contains_key("__all__"));
    assert!(!resp_fields["max_output_tokens"][0]
        .params
        .contains_key("max"));
    let resp_schema: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "conversation": "conv_1",
        "previous_response_id": "resp_1"
    }))
    .expect("resp schema case");
    assert_both_traits(&resp_schema);
    assert!(resp_schema
        .validate()
        .expect_err("schema error")
        .field_errors()
        .contains_key("__all__"));

    let chat_json_schema = serde_json::to_value(schemars::schema_for!(ChatCompletionRequest))
        .expect("chat schema serializes");
    assert_eq!(
        chat_json_schema["properties"]["temperature"]["minimum"],
        json!(0.0)
    );
    assert_eq!(
        chat_json_schema["properties"]["temperature"]["maximum"],
        json!(2.0)
    );
    assert_eq!(chat_json_schema["properties"]["n"]["minimum"], json!(1));
    assert_eq!(chat_json_schema["properties"]["n"]["maximum"], json!(128));
    let msg_json_schema = serde_json::to_value(schemars::schema_for!(CreateMessageRequest))
        .expect("messages schema serializes");
    assert_eq!(
        msg_json_schema["properties"]["model"]["minLength"],
        json!(1)
    );
    assert_eq!(
        msg_json_schema["properties"]["messages"]["minItems"],
        json!(1)
    );
    let resp_json_schema = serde_json::to_value(schemars::schema_for!(ResponsesRequest))
        .expect("responses schema serializes");
    assert_eq!(
        resp_json_schema["properties"]["max_output_tokens"]["minimum"],
        json!(1)
    );
    assert_eq!(
        resp_json_schema["properties"]["repetition_penalty"]["maximum"],
        json!(2.0)
    );
}
