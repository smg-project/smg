use openai_protocol::{generate::GenerateRequest, sampling_params::SamplingParams};
use serde_json::{json, Value};
use validator::{Validate, ValidateArgs};

fn custom_params_payload() -> Value {
    json!({
        "nested": {
            "list": [1, "two", true, null, {"leaf": null}],
            "object": {"key": "value"}
        },
        "string": "custom",
        "number": 42.5,
        "bool": false,
        "null": null
    })
}

#[test]
fn sampling_params_preserve_custom_params_round_trip() {
    let input = json!({
        "temperature": 0.5,
        "custom_params": custom_params_payload()
    });

    let sampling_params: SamplingParams =
        serde_json::from_value(input.clone()).expect("sampling params should deserialize");
    let output = serde_json::to_value(sampling_params).expect("sampling params should serialize");

    assert_eq!(
        output, input,
        "custom_params must survive the typed round-trip"
    );
}

#[test]
fn generate_request_preserves_nested_custom_params_round_trip() {
    let custom_params = custom_params_payload();
    let input = json!({
        "text": "hello",
        "sampling_params": {
            "temperature": 0.5,
            "custom_params": custom_params.clone()
        }
    });

    let request: GenerateRequest =
        serde_json::from_value(input).expect("generate request should deserialize");
    assert!(
        !request.other.contains_key("custom_params"),
        "nested custom_params must not leak into the request catch-all"
    );

    let output = serde_json::to_value(request).expect("generate request should serialize");
    assert_eq!(
        output.pointer("/sampling_params/custom_params"),
        Some(&custom_params),
        "nested custom_params must survive the typed round-trip"
    );
    assert!(
        output.get("custom_params").is_none(),
        "nested custom_params must not be serialized at the request top level"
    );
}

/// The generate form bounds no count of stop sequences; each one is held to
/// the length bound of every form.
#[test]
fn a_stop_sequence_longer_than_the_bound_is_refused_and_the_count_is_free() {
    let params = |stop: Value| -> SamplingParams {
        serde_json::from_value(json!({ "stop": stop })).expect("well-formed sampling params")
    };

    assert!(params(json!(["s".repeat(1024)])).validate().is_ok());
    assert!(params(json!(vec!["END"; 65])).validate().is_ok());

    for stop in [json!("s".repeat(1025)), json!(["a", "s".repeat(1025)])] {
        let errors = params(stop).validate().unwrap_err();
        let error = &errors.field_errors()["stop"][0];
        assert_eq!(error.code, "stop_sequence_too_long");
        assert!(
            error
                .message
                .as_deref()
                .is_some_and(|m| m.contains("at most 1024 bytes")),
            "{:?}",
            error.message
        );
    }
}

#[test]
fn sampling_params_direct_deserialize_covers_all_fields_duplicates_and_sequences() {
    let full: SamplingParams = serde_json::from_str(
        r#"{
            "top_p":0.95,"top_k":40,"frequency_penalty":0.2,"presence_penalty":-0.2,
            "repetition_penalty":1.1,"stop":["END"],"ignore_eos":true,
            "skip_special_tokens":false,"json_schema":"{}","min_p":0.05,
            "min_new_tokens":4,"stop_token_ids":[1,2],"no_stop_trim":true,
            "n":3,"sampling_seed":99,"custom_params":{"z":1,"a":2},
            "temperature":0.7,"max_new_tokens":32,"unknown_ignored":{"x":[1]}
        }"#,
    )
    .unwrap();
    assert_eq!(full.temperature, Some(0.7));
    assert_eq!(full.max_new_tokens, Some(32));
    assert_eq!(full.top_p, Some(0.95));
    assert_eq!(full.top_k, Some(40));
    assert_eq!(full.frequency_penalty, Some(0.2));
    assert_eq!(full.presence_penalty, Some(-0.2));
    assert_eq!(full.repetition_penalty, Some(1.1));
    assert_eq!(full.ignore_eos, Some(true));
    assert_eq!(full.skip_special_tokens, Some(false));
    assert_eq!(full.json_schema.as_deref(), Some("{}"));
    assert_eq!(full.min_p, Some(0.05));
    assert_eq!(full.min_new_tokens, Some(4));
    assert_eq!(full.stop_token_ids.as_deref(), Some(&[1, 2][..]));
    assert_eq!(full.no_stop_trim, Some(true));
    assert_eq!(full.n, Some(3));
    assert_eq!(full.sampling_seed, Some(99));
    assert!(full.custom_params.is_some());
    assert!(full.validate().is_ok());
    assert!(full.validate_with_args(()).is_ok());

    for (input, expected) in [
        (
            r#"{"temperature":null,"temperature":0.5}"#,
            "duplicate field `temperature`",
        ),
        (
            r#"{"max_new_tokens":null,"max_new_tokens":8}"#,
            "duplicate field `max_new_tokens`",
        ),
        (
            r#"{"temperature":0.5,"top_p":0.9,"temperature":0.7}"#,
            "duplicate field `temperature`",
        ),
        (
            r#"{"max_new_tokens":8,"top_p":0.9,"max_new_tokens":16}"#,
            "duplicate field `max_new_tokens`",
        ),
        (r#"{"top_p":null,"top_p":0.9}"#, "duplicate field `top_p`"),
        (
            r#"{"regex":"a","ebnf":"b","regex":"c"}"#,
            "duplicate field `regex`",
        ),
    ] {
        let err = serde_json::from_str::<SamplingParams>(input)
            .unwrap_err()
            .to_string();
        assert!(err.contains(expected), "{input} -> {err}");
    }

    let seq: SamplingParams = serde_json::from_str(
        r#"[0.5,16,0.9,20,0.0,0.0,1.0,"END",false,true,null,"[a-z]+",null,0.1,2,[1],false,1,7,{"k":1}]"#,
    )
    .unwrap();
    assert_eq!(seq.temperature, Some(0.5));
    assert_eq!(seq.max_new_tokens, Some(16));
    assert_eq!(seq.regex.as_deref(), Some("[a-z]+"));
    assert_eq!(seq.sampling_seed, Some(7));

    let short_err = serde_json::from_str::<SamplingParams>("[0.5,16]")
        .unwrap_err()
        .to_string();
    assert!(short_err.contains("invalid length 2"));
}

#[test]
fn sampling_params_direct_validate_preserves_ranges_nan_and_schema_precedence() {
    let mut nan_ok = SamplingParams {
        temperature: Some(f32::NAN),
        frequency_penalty: Some(f32::NAN),
        presence_penalty: Some(f32::NAN),
        repetition_penalty: Some(f32::NAN),
        min_p: Some(f32::NAN),
        ..SamplingParams::default()
    };
    assert!(nan_ok.validate().is_ok());
    assert!(nan_ok.validate_with_args(()).is_ok());
    nan_ok.top_p = Some(f32::NAN);
    assert!(nan_ok.validate().is_err());

    let multi: SamplingParams = serde_json::from_value(json!({
        "temperature": -0.1,
        "top_p": 0.0,
        "top_k": 0,
        "frequency_penalty": 2.5,
        "presence_penalty": -2.5,
        "repetition_penalty": 2.5,
        "min_p": 1.5,
        "n": 129,
        "min_new_tokens": 20,
        "max_new_tokens": 10,
        "regex": "a",
        "ebnf": "b"
    }))
    .unwrap();
    let errs = multi.validate().unwrap_err();
    let fields = errs.field_errors();
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "min_p",
        "n",
    ] {
        assert!(fields.contains_key(key), "missing {key}");
    }
    assert!(!fields.contains_key("__all__"));

    for (pair, expected_field) in [
        (json!({"regex": "a", "ebnf": "b"}), "ebnf"),
        (json!({"regex": "a", "json_schema": "{}"}), "json_schema"),
        (json!({"ebnf": "b", "json_schema": "{}"}), "json_schema"),
        (
            json!({"min_new_tokens": 20, "max_new_tokens": 10}),
            "min_new_tokens",
        ),
    ] {
        let p: SamplingParams = serde_json::from_value(pair).unwrap();
        let errs = p.validate().unwrap_err();
        let all = &errs.field_errors()["__all__"][0];
        assert_eq!(all.params.get("field"), Some(&json!(expected_field)));
    }
}
