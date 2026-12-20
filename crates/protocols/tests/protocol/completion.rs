//! The legacy completion types against the public API's shape.

use openai_protocol::completion::{
    CompletionPrompt, CompletionRequest, CompletionResponse, CompletionStreamResponse,
};
use serde_json::{json, Value};
use validator::{Validate, ValidateArgs};

/// A choice without log probabilities writes `"logprobs": null`, as the
/// public API sends it and a chat choice writes it, in a body and in a
/// chunk; a choice with them writes them as before.
#[test]
fn a_completion_choice_writes_logprobs_as_null_when_none_were_asked_for() {
    let body: CompletionResponse = serde_json::from_value(json!({
        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "Hello", "index": 0, "finish_reason": "stop"}]
    }))
    .unwrap();
    let written = serde_json::to_value(&body).unwrap();
    assert_eq!(
        written["choices"][0].get("logprobs"),
        Some(&Value::Null),
        "a body's choice writes the key as null: {written}"
    );

    let chunk: CompletionStreamResponse = serde_json::from_value(json!({
        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "Hel", "index": 0, "finish_reason": null}]
    }))
    .unwrap();
    let written = serde_json::to_value(&chunk).unwrap();
    assert_eq!(
        written["choices"][0].get("logprobs"),
        Some(&Value::Null),
        "a chunk's choice writes the key as null: {written}"
    );

    let logprobs = json!({
        "tokens": ["Hello"], "token_logprobs": [-0.5],
        "top_logprobs": [{"Hello": -0.5}], "text_offset": [0]
    });
    let with: CompletionResponse = serde_json::from_value(json!({
        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "Hello", "index": 0, "logprobs": logprobs, "finish_reason": "stop"}]
    }))
    .unwrap();
    let written = serde_json::to_value(&with).unwrap();
    assert_eq!(
        written["choices"][0].get("logprobs"),
        Some(&logprobs),
        "a choice with log probabilities writes them as they were"
    );
}

#[test]
fn completion_request_direct_deserialize_and_validate_cover_all_fields_and_edge_cases() {
    fn assert_both_traits<'v_a, T: Validate + ValidateArgs<'v_a, Args = ()>>(req: &T) {
        assert_eq!(req.validate(), req.validate_with_args(()));
    }

    // Optional fields and non-alphabetical unknown keys before required model/prompt.
    let full_json = r#"{
        "z_extra": 1,
        "a_extra": "two",
        "z_extra": 3,
        "best_of": 2,
        "echo": true,
        "frequency_penalty": 0.5,
        "logit_bias": {"1": 2.0},
        "logprobs": 3,
        "n": 2,
        "presence_penalty": -0.5,
        "seed": 42,
        "stop": ["END"],
        "stream": false,
        "suffix": "!",
        "top_p": 0.9,
        "user": "u1",
        "top_k": 40,
        "min_p": 0.05,
        "min_tokens": 1,
        "repetition_penalty": 1.1,
        "regex": "[a-z]+",
        "stop_token_ids": [7, 8],
        "no_stop_trim": true,
        "ignore_eos": true,
        "skip_special_tokens": false,
        "lora_path": "lora_a",
        "session_params": {"k": "v"},
        "return_hidden_states": true,
        "sampling_seed": 99,
        "rid": "rid-1",
        "max_tokens": 16,
        "temperature": 0.7,
        "prompt": "hello",
        "model": "m"
    }"#;
    let req: CompletionRequest = serde_json::from_str(full_json).unwrap();
    assert_eq!(req.model, "m");
    assert_eq!(req.prompt, CompletionPrompt::Text("hello".to_string()));
    assert_eq!(req.best_of, Some(2));
    assert!(req.echo);
    assert_eq!(req.frequency_penalty, Some(0.5));
    assert_eq!(req.logit_bias.as_ref().and_then(|m| m.get("1")), Some(&2.0));
    assert_eq!(req.logprobs, Some(3));
    assert_eq!(req.max_tokens, Some(16));
    assert_eq!(req.n, Some(2));
    assert_eq!(req.presence_penalty, Some(-0.5));
    assert_eq!(req.seed, Some(42));
    assert!(req.stop.is_some());
    assert!(!req.stream);
    assert_eq!(req.suffix.as_deref(), Some("!"));
    assert_eq!(req.temperature, Some(0.7));
    assert_eq!(req.top_p, Some(0.9));
    assert_eq!(req.user.as_deref(), Some("u1"));
    assert_eq!(req.top_k, Some(40));
    assert_eq!(req.min_p, Some(0.05));
    assert_eq!(req.min_tokens, Some(1));
    assert_eq!(req.repetition_penalty, Some(1.1));
    assert_eq!(req.regex.as_deref(), Some("[a-z]+"));
    assert_eq!(req.stop_token_ids.as_deref(), Some(&[7, 8][..]));
    assert!(req.no_stop_trim);
    assert!(req.ignore_eos);
    assert!(!req.skip_special_tokens);
    assert_eq!(req.lora_path.as_deref(), Some("lora_a"));
    assert_eq!(
        req.session_params.as_ref().and_then(|m| m.get("k")),
        Some(&json!("v"))
    );
    assert!(req.return_hidden_states);
    assert_eq!(req.sampling_seed, Some(99));
    assert_eq!(req.rid.as_deref(), Some("rid-1"));
    assert_eq!(req.other.get("z_extra"), Some(&json!(3)));
    assert_eq!(req.other.get("a_extra"), Some(&json!("two")));
    assert_both_traits(&req);
    assert!(req.validate().is_ok());

    // Null-bool defaults and owned-string keys via from_value.
    let defaults: CompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "prompt": "hi",
        "echo": null,
        "stream": null,
        "no_stop_trim": null,
        "ignore_eos": null,
        "skip_special_tokens": null,
        "return_hidden_states": null,
        "ebnf": "root ::= 'a'",
        "json_schema": null,
        "stream_options": null,
        "extra_from_value": 42
    }))
    .unwrap();
    assert!(!defaults.echo);
    assert!(!defaults.stream);
    assert!(!defaults.no_stop_trim);
    assert!(!defaults.ignore_eos);
    assert!(defaults.skip_special_tokens);
    assert!(!defaults.return_hidden_states);
    assert_eq!(defaults.ebnf.as_deref(), Some("root ::= 'a'"));
    assert_eq!(defaults.other.get("extra_from_value"), Some(&json!(42)));
    assert!(defaults.validate().is_ok());

    // Missing required fields (model checked before prompt) and non-map input.
    let empty_err = serde_json::from_str::<CompletionRequest>("{}").unwrap_err();
    assert!(empty_err.to_string().contains("missing field `model`"));
    let no_prompt = serde_json::from_str::<CompletionRequest>(r#"{"model":"m"}"#).unwrap_err();
    assert!(no_prompt.to_string().contains("missing field `prompt`"));
    assert!(serde_json::from_str::<CompletionRequest>(r#"["m","p"]"#).is_err());

    // Duplicate keys across fast and optional loops (including required after optional).
    for (body, key) in [
        (r#"{"model":"a","model":"b","prompt":"p"}"#, "model"),
        (r#"{"model":"a","prompt":"p","prompt":"q"}"#, "prompt"),
        (
            r#"{"model":"a","prompt":"p","max_tokens":1,"max_tokens":2}"#,
            "max_tokens",
        ),
        (
            r#"{"model":"a","prompt":"p","user":"u","model":"b"}"#,
            "model",
        ),
        (
            r#"{"user":"u","model":"a","prompt":"p","user":"v"}"#,
            "user",
        ),
        (
            r#"{"echo":true,"model":"a","prompt":"p","prompt":"q"}"#,
            "prompt",
        ),
    ] {
        let err = serde_json::from_str::<CompletionRequest>(body).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("duplicate field `{key}`")),
            "expected duplicate `{key}`, got: {err}"
        );
    }

    // Multi-field error collection skips schema ("__all__"); valid fields run schema.
    let mut bad: CompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "prompt": [],
        "best_of": 21,
        "temperature": 3.0,
        "n": 0,
        "top_p": 0.0,
        "top_k": 0,
        "stream": false,
        "stream_options": {"include_usage": true}
    }))
    .unwrap();
    assert_both_traits(&bad);
    let errs = bad.validate().unwrap_err();
    let fields = errs.field_errors();
    for key in ["prompt", "best_of", "temperature", "n", "top_p", "top_k"] {
        assert!(fields.contains_key(key), "missing {key}: {fields:?}");
    }
    assert!(!fields.contains_key("__all__"));
    assert_eq!(fields["temperature"][0].code, "range");
    assert_eq!(fields["temperature"][0].params["min"], json!(0.0));
    assert_eq!(fields["temperature"][0].params["max"], json!(2.0));
    assert!(fields["top_p"][0].params.contains_key("value"));

    // NaN on f32 range matches validator's ValidateRange.
    bad = serde_json::from_value(json!({"model": "m", "prompt": "ok"})).unwrap();
    bad.temperature = Some(f32::NAN);
    assert!(bad.validate().is_ok());

    // Schema error fires when fields are valid.
    let schema_bad: CompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "prompt": "ok",
        "stream": false,
        "stream_options": {"include_usage": true}
    }))
    .unwrap();
    assert_both_traits(&schema_bad);
    assert!(schema_bad
        .validate()
        .unwrap_err()
        .field_errors()
        .contains_key("__all__"));

    // JsonSchema preserves range bounds after removing #[validate(range(...))].
    let schema = serde_json::to_value(schemars::schema_for!(CompletionRequest)).unwrap();
    assert_eq!(schema["properties"]["best_of"]["maximum"], json!(20));
    assert_eq!(schema["properties"]["temperature"]["minimum"], json!(0.0));
    assert_eq!(schema["properties"]["temperature"]["maximum"], json!(2.0));
    assert_eq!(schema["properties"]["n"]["minimum"], json!(1));
    assert_eq!(schema["properties"]["n"]["maximum"], json!(128));
    assert_eq!(schema["properties"]["max_tokens"]["minimum"], json!(0));
}
