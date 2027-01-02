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
fn generate_request_implements_validate_and_validate_args_and_preserves_error_shapes() {
    use validator::ValidateArgs;

    fn assert_validate_args<T: Validate + for<'a> ValidateArgs<'a, Args = ()>>() {}
    assert_validate_args::<GenerateRequest>();

    let valid: GenerateRequest = serde_json::from_str(
        r#"{"text":"hello","sampling_params":{"temperature":0.7,"max_new_tokens":16}}"#,
    )
    .expect("valid request");
    assert_eq!(valid.model, "unknown");
    assert!(valid.log_metrics);
    assert!(valid.validate().is_ok());
    assert!(valid.validate_with_args(()).is_ok());

    let nested_bad: GenerateRequest =
        serde_json::from_str(r#"{"sampling_params":{"temperature":-1.0,"n":0}}"#)
            .expect("parses before validate");
    let err = nested_bad.validate().unwrap_err();
    let err_json = serde_json::to_value(&err).unwrap();
    assert!(err_json.pointer("/sampling_params/temperature").is_some());
    assert!(err_json.pointer("/sampling_params/n").is_some());
    assert!(err_json.get("__all__").is_none());

    let schema_bad: GenerateRequest = serde_json::from_str(r"{}").expect("empty object parses");
    let schema_err = schema_bad.validate_with_args(()).unwrap_err();
    assert_eq!(
        schema_err.field_errors()["__all__"][0].code,
        "missing_required_parameter"
    );
}

#[test]
fn generate_request_custom_deserialize_handles_all_fields_duplicates_nulls_and_paths() {
    let full = r#"{
        "text":"hello","model":"m","input_ids":[1,2],"input_embeds":[[0.1]],
        "image_data":"a.png","video_data":null,"audio_data":["a.wav"],
        "sampling_params":{"temperature":0.5,"max_new_tokens":8,"n":2},
        "return_logprob":true,"logprob_start_len":0,"top_logprobs_num":3,
        "token_ids_logprob":[1],"return_text_in_logprobs":true,
        "return_prompt_token_ids":null,"stream":null,"log_metrics":false,
        "return_hidden_states":true,"modalities":["image"],
        "session_params":{"sid":"s1"},"lora_path":"/a","lora_id":"l1",
        "custom_logit_processor":"p","bootstrap_host":"127.0.0.1",
        "bootstrap_port":8000,"bootstrap_room":7,"bootstrap_pair_key":"k",
        "data_parallel_rank":1,"background":true,"conversation_id":"c1",
        "priority":2,"extra_key":"e","no_logs":true,"custom_labels":{"a":"b"},
        "return_bytes":true,"return_entropy":true,"rid":"r1",
        "ext_a":1,"ext_a":2,"\u0065xt_b":"ok"
    }"#;
    let req: GenerateRequest = serde_json::from_str(full).expect("full request parses");
    assert_eq!(req.model, "m");
    assert!(!req.stream);
    assert!(!req.return_prompt_token_ids);
    assert!(!req.log_metrics);
    assert_eq!(req.other.get("ext_a"), Some(&json!(2)));
    assert_eq!(req.other.get("ext_b"), Some(&json!("ok")));
    assert!(req.validate().is_ok());

    for bad in [
        r#"{"text":"a","text":"b"}"#,
        r#"{"text":"a","model":"m1","model":"m2"}"#,
        r#"{"text":"a","rid":"1","rid":"2"}"#,
        r#"{"text":"a","log_metrics":null}"#,
        r#"{"text":"a","model":null}"#,
        r#"["text"]"#,
    ] {
        assert!(
            serde_json::from_str::<GenerateRequest>(bad).is_err(),
            "{bad}"
        );
    }

    #[cfg(feature = "axum")]
    {
        use axum::{
            body::{to_bytes, Body},
            extract::FromRequest,
            http::{Request, StatusCode},
        };
        use openai_protocol::validated::ValidatedJson;

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        for (body, expected_param) in [
            (r#"{"text":"hi","priority":"bad"}"#, "priority"),
            (
                r#"{"text":"hi","sampling_params":{"temperature":"x"}}"#,
                "sampling_params.temperature",
            ),
        ] {
            let req = Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("request");
            let Err(resp) = rt.block_on(ValidatedJson::<GenerateRequest>::from_request(req, &()))
            else {
                panic!("expected refusal for {body}");
            };
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let bytes = rt
                .block_on(to_bytes(resp.into_body(), usize::MAX))
                .expect("body");
            let env: Value = serde_json::from_slice(&bytes).expect("json");
            assert_eq!(env["error"]["param"], expected_param, "{env}");
        }
    }
}

#[test]
fn generate_request_sampling_params_seed_matches_derived_wire_and_errors() {
    #[derive(Debug, serde::Deserialize)]
    struct DerivedSamplingParams {
        sampling_params: Option<SamplingParams>,
    }

    let valid_cases = [
        r#"{"text":"hello"}"#,
        r#"{"model":"m","text":"hello","sampling_params":null}"#,
        r#"{"model":"m","text":"hello","sampling_params":{}}"#,
        r#"{"model":"m","text":"hello","sampling_params":{"max_new_tokens":16,"temperature":0}}"#,
        r#"{"model":"m","text":"hello","sampling_params":{"temperature":null,"max_new_tokens":null}}"#,
        r#"{"model":"m","text":"hello","sampling_params":{"temperature":1.5,"max_new_tokens":4294967295,"unknown_key":[1,2]}}"#,
        r#"{"model":"m","text":"hello","sampling_params":{"top_p":0.95,"temperature":0.5,"max_new_tokens":64,"top_k":40,"frequency_penalty":0.25,"presence_penalty":-0.25,"repetition_penalty":1.1,"stop":["\n","END"],"ignore_eos":false,"skip_special_tokens":true,"json_schema":"{}","min_p":0.05,"min_new_tokens":4,"stop_token_ids":[1,2],"no_stop_trim":true,"n":2,"sampling_seed":42,"custom_params":{"k":"v"},"ignored":true}}"#,
        r#"{"stream":true,"sampling_params":{"temperature":0.25,"max_new_tokens":8,"n":1},"text":"hello","model":"m","vendor_ext":7}"#,
        r#"{"vendor_first":true,"text":"hello","sampling_params":{"max_new_tokens":4,"temperature":0.5}}"#,
    ];

    for raw in valid_cases {
        let from_s: GenerateRequest = serde_json::from_str(raw).expect(raw);
        let from_b: GenerateRequest = serde_json::from_slice(raw.as_bytes()).expect(raw);
        let val: Value = serde_json::from_str(raw).expect("value");
        let from_v: GenerateRequest = serde_json::from_value(val).expect(raw);
        let derived: DerivedSamplingParams = serde_json::from_str(raw).expect(raw);
        assert_eq!(
            serde_json::to_value(&from_s.sampling_params).expect("ser sp"),
            serde_json::to_value(&derived.sampling_params).expect("ser derived sp"),
            "{raw}"
        );
        assert_eq!(
            format!("{:?}", from_s.sampling_params),
            format!("{:?}", derived.sampling_params),
            "{raw}"
        );
        let js_s = serde_json::to_string(&from_s).expect("ser s");
        assert_eq!(
            js_s,
            serde_json::to_string(&from_b).expect("ser b"),
            "{raw}"
        );
        assert_eq!(
            js_s,
            serde_json::to_string(&from_v).expect("ser v"),
            "{raw}"
        );
        let rt: GenerateRequest = serde_json::from_str(&js_s).expect("roundtrip");
        assert_eq!(serde_json::to_string(&rt).expect("ser rt"), js_s, "{raw}");
        assert!(from_s.validate().is_ok(), "{raw}");
    }

    let null_sp: GenerateRequest =
        serde_json::from_str(r#"{"text":"hi","sampling_params":null}"#).unwrap();
    assert!(null_sp.sampling_params.is_none());
    let empty_sp: GenerateRequest =
        serde_json::from_str(r#"{"text":"hi","sampling_params":{}}"#).unwrap();
    assert!(empty_sp.sampling_params.is_some());

    // Indexed Serde map keys (`visit_u64`) map by declaration order (0=temperature, 1=max_new_tokens, 2=top_p).
    {
        use serde::{
            de::{
                self,
                value::{MapDeserializer, U64Deserializer},
                IntoDeserializer,
            },
            Deserialize,
        };
        type JsonErr = serde_json::Error;

        struct IndexedSp;
        impl<'de> de::Deserializer<'de> for IndexedSp {
            type Error = JsonErr;

            fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, JsonErr> {
                let entries: Vec<(U64Deserializer<JsonErr>, Value)> = vec![
                    (0u64.into_deserializer(), json!(0.5)),
                    (1u64.into_deserializer(), json!(16)),
                    (2u64.into_deserializer(), json!(0.9)),
                    (99u64.into_deserializer(), json!("ignored")),
                ];
                visitor.visit_map(MapDeserializer::new(entries.into_iter()))
            }

            fn deserialize_option<V: de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, JsonErr> {
                visitor.visit_some(self)
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes
                byte_buf unit unit_struct newtype_struct seq tuple tuple_struct map
                struct enum identifier ignored_any
            }
        }

        enum ReqVal {
            Text(&'static str),
            Sp,
        }
        impl<'de> IntoDeserializer<'de, JsonErr> for ReqVal {
            type Deserializer = Self;

            fn into_deserializer(self) -> Self {
                self
            }
        }
        impl<'de> de::Deserializer<'de> for ReqVal {
            type Error = JsonErr;

            fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, JsonErr> {
                match self {
                    Self::Text(s) => visitor.visit_str(s),
                    Self::Sp => IndexedSp.deserialize_any(visitor),
                }
            }

            fn deserialize_option<V: de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, JsonErr> {
                match self {
                    Self::Text(s) => visitor.visit_some(s.into_deserializer()),
                    Self::Sp => IndexedSp.deserialize_option(visitor),
                }
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes
                byte_buf unit unit_struct newtype_struct seq tuple tuple_struct map
                struct enum identifier ignored_any
            }
        }

        let req = GenerateRequest::deserialize(MapDeserializer::new(
            vec![
                ("text", ReqVal::Text("hi")),
                ("sampling_params", ReqVal::Sp),
            ]
            .into_iter(),
        ))
        .expect("indexed sampling_params keys parse");
        let sp = req.sampling_params.expect("sampling_params present");
        assert_eq!(sp.temperature, Some(0.5));
        assert_eq!(sp.max_new_tokens, Some(16));
        assert_eq!(sp.top_p, Some(0.9));
    }

    for bad in [
        r#"{"text":"hi","sampling_params":{},"sampling_params":{}}"#,
        r#"{"text":"hi","sampling_params":null,"sampling_params":null}"#,
        r#"{"text":"hi","sampling_params":{"temperature":0.5,"temperature":0.6}}"#,
        r#"{"text":"hi","sampling_params":{"temperature":null,"temperature":0.5}}"#,
        r#"{"text":"hi","sampling_params":{"max_new_tokens":1,"max_new_tokens":2}}"#,
        r#"{"text":"hi","sampling_params":{"temperature":0.5,"top_p":0.9,"temperature":0.6}}"#,
        r#"{"text":"hi","sampling_params":{"max_new_tokens":1,"top_p":0.9,"max_new_tokens":2}}"#,
        r#"{"text":"hi","sampling_params":{"top_p":0.9,"top_p":0.8}}"#,
        r#"{"text":"hi","sampling_params":123}"#,
        r#"{"text":"hi","sampling_params":"bad"}"#,
        r#"{"text":"hi","sampling_params":[]}"#,
        r#"{"text":"hi","sampling_params":{"temperature":"hot"}}"#,
        r#"{"text":"hi","sampling_params":{"temperature":true}}"#,
        r#"{"text":"hi","sampling_params":{"max_new_tokens":-1}}"#,
        r#"{"text":"hi","sampling_params":{"max_new_tokens":1.5}}"#,
        r#"{"text":"hi","sampling_params":{"max_new_tokens":4294967296}}"#,
        r#"{"text":"hi","sampling_params":{"top_p":"x"}}"#,
    ] {
        let ours = serde_json::from_str::<GenerateRequest>(bad)
            .expect_err(bad)
            .to_string();
        let theirs = serde_json::from_str::<DerivedSamplingParams>(bad)
            .expect_err(bad)
            .to_string();
        assert_eq!(ours, theirs, "{bad}");
        assert!(
            serde_json::from_slice::<GenerateRequest>(bad.as_bytes()).is_err(),
            "{bad}"
        );
    }

    #[cfg(feature = "axum")]
    {
        use axum::{
            body::{to_bytes, Body},
            extract::FromRequest,
            http::{Request, StatusCode},
        };
        use openai_protocol::validated::ValidatedJson;

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        for (body, expected_param) in [
            (r#"{"text":"hi","sampling_params":123}"#, "sampling_params"),
            (
                r#"{"text":"hi","sampling_params":{"max_new_tokens":-1}}"#,
                "sampling_params.max_new_tokens",
            ),
            (
                r#"{"text":"hi","sampling_params":{"top_p":"x"}}"#,
                "sampling_params.top_p",
            ),
        ] {
            let req = Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("request");
            let Err(resp) = rt.block_on(ValidatedJson::<GenerateRequest>::from_request(req, &()))
            else {
                panic!("expected refusal for {body}");
            };
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let bytes = rt
                .block_on(to_bytes(resp.into_body(), usize::MAX))
                .expect("body");
            let env: Value = serde_json::from_slice(&bytes).expect("json");
            assert_eq!(env["error"]["param"], expected_param, "{env}");
        }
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
    let nan_all = SamplingParams {
        temperature: Some(f32::NAN),
        top_p: Some(f32::NAN),
        frequency_penalty: Some(f32::NAN),
        presence_penalty: Some(f32::NAN),
        repetition_penalty: Some(f32::NAN),
        min_p: Some(f32::NAN),
        ..SamplingParams::default()
    };
    let nan_errs = nan_all.validate().unwrap_err();
    assert!(nan_all.validate_with_args(()).is_err());
    for key in [
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "min_p",
    ] {
        assert!(nan_errs.field_errors().contains_key(key), "missing {key}");
    }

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
