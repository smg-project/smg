use openai_protocol::{
    common::{CompletionTokensDetails, LogProbs, PromptTokenUsageInfo, Usage},
    completion::{
        CompletionChoice, CompletionPrompt, CompletionRequest, CompletionResponse,
        CompletionStreamChoice, CompletionStreamResponse,
    },
};
use serde_json::{json, Value};
use validator::{Validate, ValidateArgs};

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

#[test]
fn completion_response_and_stream_chunk_direct_serialize_preserve_wire_order_and_fields() {
    use std::collections::HashMap;

    fn sample_logprobs() -> LogProbs {
        let mut top = HashMap::new();
        top.insert("hi".to_string(), -0.5);
        LogProbs {
            tokens: vec!["hi".to_string()],
            token_logprobs: vec![Some(-0.5)],
            top_logprobs: vec![Some(top)],
            text_offset: vec![0],
        }
    }

    fn assert_all_json_paths<T: serde::Serialize + serde::de::DeserializeOwned>(
        value: &T,
        expected_compact: &str,
    ) {
        let compact = serde_json::to_string(value).unwrap();
        assert_eq!(compact, expected_compact);
        assert_eq!(serde_json::to_vec(value).unwrap(), compact.as_bytes());
        let expected_val: Value = serde_json::from_str(expected_compact).unwrap();
        let pretty = serde_json::to_string_pretty(value).unwrap();
        assert_eq!(pretty, serde_json::to_string_pretty(&expected_val).unwrap());
        assert_eq!(serde_json::to_value(value).unwrap(), expected_val);
        let round_trip: T = serde_json::from_str(&compact).unwrap();
        assert_eq!(serde_json::to_string(&round_trip).unwrap(), compact);
    }

    let min_choice = CompletionChoice {
        text: String::new(),
        index: 0,
        logprobs: None,
        finish_reason: None,
        matched_stop: None,
    };
    assert_all_json_paths(
        &min_choice,
        r#"{"text":"","index":0,"logprobs":null,"finish_reason":null}"#,
    );

    let full_choice = CompletionChoice {
        text: "Hello \"world\"\n\\tab".to_string(),
        index: 2,
        logprobs: Some(sample_logprobs()),
        finish_reason: Some("stop".to_string()),
        matched_stop: Some(json!(50256)),
    };
    assert_all_json_paths(
        &full_choice,
        r#"{"text":"Hello \"world\"\n\\tab","index":2,"logprobs":{"tokens":["hi"],"token_logprobs":[-0.5],"top_logprobs":[{"hi":-0.5}],"text_offset":[0]},"finish_reason":"stop","matched_stop":50256}"#,
    );

    let min_resp = CompletionResponse {
        id: "cmpl-1".to_string(),
        object: "text_completion".to_string(),
        created: 0,
        model: "m".to_string(),
        choices: vec![],
        usage: None,
        system_fingerprint: None,
    };
    assert_all_json_paths(
        &min_resp,
        r#"{"id":"cmpl-1","object":"text_completion","created":0,"model":"m","choices":[]}"#,
    );

    let full_resp = CompletionResponse {
        id: "cmpl-2".to_string(),
        object: "text_completion".to_string(),
        created: 1700000000,
        model: "m".to_string(),
        choices: vec![min_choice, full_choice],
        usage: Some(Usage {
            prompt_tokens: 5,
            completion_tokens: 6,
            total_tokens: 11,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }),
        system_fingerprint: Some("fp_123".to_string()),
    };
    assert_all_json_paths(
        &full_resp,
        r#"{"id":"cmpl-2","object":"text_completion","created":1700000000,"model":"m","choices":[{"text":"","index":0,"logprobs":null,"finish_reason":null},{"text":"Hello \"world\"\n\\tab","index":2,"logprobs":{"tokens":["hi"],"token_logprobs":[-0.5],"top_logprobs":[{"hi":-0.5}],"text_offset":[0]},"finish_reason":"stop","matched_stop":50256}],"usage":{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11},"system_fingerprint":"fp_123"}"#,
    );

    let min_sch = CompletionStreamChoice {
        text: "Hel".to_string(),
        index: 0,
        logprobs: None,
        finish_reason: None,
    };
    assert_all_json_paths(
        &min_sch,
        r#"{"text":"Hel","index":0,"logprobs":null,"finish_reason":null}"#,
    );

    let full_sch = CompletionStreamChoice {
        text: "lo\t\"stream\"".to_string(),
        index: 1,
        logprobs: Some(sample_logprobs()),
        finish_reason: Some("length".to_string()),
    };
    assert_all_json_paths(
        &full_sch,
        r#"{"text":"lo\t\"stream\"","index":1,"logprobs":{"tokens":["hi"],"token_logprobs":[-0.5],"top_logprobs":[{"hi":-0.5}],"text_offset":[0]},"finish_reason":"length"}"#,
    );

    let min_chunk = CompletionStreamResponse {
        id: "cmpl-s1".to_string(),
        object: "text_completion".to_string(),
        created: 1700000000,
        choices: vec![min_sch],
        model: "m".to_string(),
        system_fingerprint: None,
        usage: None,
    };
    assert_all_json_paths(
        &min_chunk,
        r#"{"id":"cmpl-s1","object":"text_completion","created":1700000000,"choices":[{"text":"Hel","index":0,"logprobs":null,"finish_reason":null}],"model":"m"}"#,
    );

    let full_chunk = CompletionStreamResponse {
        id: "cmpl-s2".to_string(),
        object: "text_completion".to_string(),
        created: 1700000001,
        choices: vec![full_sch],
        model: "m".to_string(),
        system_fingerprint: Some("fp_stream".to_string()),
        usage: Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 4,
            total_tokens: 14,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }),
    };
    assert_all_json_paths(
        &full_chunk,
        r#"{"id":"cmpl-s2","object":"text_completion","created":1700000001,"choices":[{"text":"lo\t\"stream\"","index":1,"logprobs":{"tokens":["hi"],"token_logprobs":[-0.5],"top_logprobs":[{"hi":-0.5}],"text_offset":[0]},"finish_reason":"length"}],"model":"m","system_fingerprint":"fp_stream","usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}"#,
    );

    let len6_resp_usage = CompletionResponse {
        usage: Some(Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
            total_tokens: 3,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }),
        ..min_resp.clone()
    };
    assert_all_json_paths(
        &len6_resp_usage,
        r#"{"id":"cmpl-1","object":"text_completion","created":0,"model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}"#,
    );

    let len6_resp_fp = CompletionResponse {
        system_fingerprint: Some("fp_only".to_string()),
        ..min_resp.clone()
    };
    assert_all_json_paths(
        &len6_resp_fp,
        r#"{"id":"cmpl-1","object":"text_completion","created":0,"model":"m","choices":[],"system_fingerprint":"fp_only"}"#,
    );

    let len6_chunk_fp = CompletionStreamResponse {
        choices: vec![],
        system_fingerprint: Some("fp_only".to_string()),
        ..min_chunk.clone()
    };
    assert_all_json_paths(
        &len6_chunk_fp,
        r#"{"id":"cmpl-s1","object":"text_completion","created":1700000000,"choices":[],"model":"m","system_fingerprint":"fp_only"}"#,
    );

    let len6_chunk_usage = CompletionStreamResponse {
        choices: vec![],
        usage: Some(Usage {
            prompt_tokens: 2,
            completion_tokens: 3,
            total_tokens: 5,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }),
        ..min_chunk.clone()
    };
    assert_all_json_paths(
        &len6_chunk_usage,
        r#"{"id":"cmpl-s1","object":"text_completion","created":1700000000,"choices":[],"model":"m","usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}"#,
    );

    // Schema omits Option<T> fields from required (logprobs/finish_reason still serialize as null).
    for (schema, required, optional) in [
        (
            serde_json::to_value(schemars::schema_for!(CompletionResponse)).unwrap(),
            &["id", "object", "created", "model", "choices"][..],
            &["usage", "system_fingerprint"][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(CompletionChoice)).unwrap(),
            &["text", "index"][..],
            &["logprobs", "finish_reason", "matched_stop"][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(CompletionStreamResponse)).unwrap(),
            &["id", "object", "created", "choices", "model"][..],
            &["system_fingerprint", "usage"][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(CompletionStreamChoice)).unwrap(),
            &["text", "index"][..],
            &["logprobs", "finish_reason"][..],
        ),
    ] {
        let req = schema["required"].as_array().unwrap();
        for k in required {
            assert!(req.contains(&json!(k)), "missing required {k}");
        }
        for k in optional {
            assert!(!req.contains(&json!(k)), "unexpected required {k}");
        }
    }
}

#[test]
fn completion_response_and_stream_chunk_preserve_serde_option_tags_skip_field_and_len() {
    use std::{collections::HashMap, fmt};

    use serde::{
        ser::{self, SerializeMap, SerializeSeq, SerializeStruct, Serializer},
        Serialize,
    };

    #[derive(Debug, PartialEq)]
    enum Ev {
        StructStart(&'static str, usize),
        Field(&'static str),
        Skip(&'static str),
        Some,
        None,
        Val,
        StructEnd,
    }

    #[derive(Debug)]
    struct RecErr(String);
    impl fmt::Display for RecErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for RecErr {}
    impl ser::Error for RecErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct Rec(Vec<Ev>);

    struct StructRec<'a> {
        rec: &'a mut Rec,
        expected: usize,
        seen: usize,
    }

    impl SerializeStruct for StructRec<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), RecErr> {
            self.seen += 1;
            self.rec.0.push(Ev::Field(key));
            value.serialize(&mut *self.rec)
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.rec.0.push(Ev::Skip(key));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            assert_eq!(self.seen, self.expected, "struct len hint mismatch");
            self.rec.0.push(Ev::StructEnd);
            Ok(())
        }
    }

    struct SeqRec<'a>(&'a mut Rec);
    impl SerializeSeq for SeqRec<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut *self.0)
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }

    struct MapRec<'a>(&'a mut Rec);
    impl SerializeMap for MapRec<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
            k.serialize(&mut *self.0)
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut *self.0)
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }

    struct Unsupported;
    impl ser::SerializeTuple for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }
    impl ser::SerializeTupleStruct for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }
    impl ser::SerializeTupleVariant for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }
    impl ser::SerializeStructVariant for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            _: &'static str,
            _: &T,
        ) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }

    impl<'a> Serializer for &'a mut Rec {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = SeqRec<'a>;
        type SerializeTuple = Unsupported;
        type SerializeTupleStruct = Unsupported;
        type SerializeTupleVariant = Unsupported;
        type SerializeMap = MapRec<'a>;
        type SerializeStruct = StructRec<'a>;
        type SerializeStructVariant = Unsupported;

        fn serialize_bool(self, _: bool) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_i8(self, _: i8) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_i16(self, _: i16) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_i32(self, _: i32) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_i64(self, _: i64) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_u8(self, _: u8) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_u16(self, _: u16) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_u32(self, _: u32) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_u64(self, _: u64) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_f32(self, _: f32) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_f64(self, _: f64) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_char(self, _: char) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_str(self, _: &str) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_none(self) -> Result<(), RecErr> {
            self.0.push(Ev::None);
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), RecErr> {
            self.0.push(Ev::Some);
            value.serialize(self)
        }
        fn serialize_unit(self) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), RecErr> {
            self.0.push(Ev::Val);
            Ok(())
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            value: &T,
        ) -> Result<(), RecErr> {
            value.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            value: &T,
        ) -> Result<(), RecErr> {
            value.serialize(self)
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<SeqRec<'a>, RecErr> {
            Ok(SeqRec(self))
        }
        fn serialize_tuple(self, _: usize) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn serialize_map(self, _: Option<usize>) -> Result<MapRec<'a>, RecErr> {
            Ok(MapRec(self))
        }
        fn serialize_struct(self, name: &'static str, len: usize) -> Result<StructRec<'a>, RecErr> {
            self.0.push(Ev::StructStart(name, len));
            Ok(StructRec {
                rec: self,
                expected: len,
                seen: 0,
            })
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
    }

    fn record<T: Serialize>(v: &T) -> Vec<Ev> {
        let mut rec = Rec(Vec::new());
        v.serialize(&mut rec).unwrap();
        rec.0
    }

    let mut top = HashMap::new();
    top.insert("hi".to_string(), -0.5);
    let lp = LogProbs {
        tokens: vec!["hi".to_string()],
        token_logprobs: vec![Some(-0.5)],
        top_logprobs: vec![Some(top)],
        text_offset: vec![0],
    };
    let usage = Usage {
        prompt_tokens: 1,
        completion_tokens: 2,
        total_tokens: 3,
        prompt_tokens_details: None,
        completion_tokens_details: None,
    };

    let min_choice = CompletionChoice {
        text: "a".to_string(),
        index: 0,
        logprobs: None,
        finish_reason: None,
        matched_stop: None,
    };
    assert_eq!(
        record(&min_choice),
        vec![
            Ev::StructStart("CompletionChoice", 4),
            Ev::Field("text"),
            Ev::Val,
            Ev::Field("index"),
            Ev::Val,
            Ev::Field("logprobs"),
            Ev::None,
            Ev::Field("finish_reason"),
            Ev::None,
            Ev::Skip("matched_stop"),
            Ev::StructEnd,
        ]
    );

    let full_choice = CompletionChoice {
        text: "a".to_string(),
        index: 1,
        logprobs: Some(lp.clone()),
        finish_reason: Some("stop".to_string()),
        matched_stop: Some(json!("END")),
    };
    let ev = record(&full_choice);
    assert_eq!(ev[0], Ev::StructStart("CompletionChoice", 5));
    assert!(ev.windows(3).any(|w| w
        == [
            Ev::Field("logprobs"),
            Ev::Some,
            Ev::StructStart("LogProbs", 4)
        ]));
    assert!(ev
        .windows(3)
        .any(|w| w == [Ev::Field("finish_reason"), Ev::Some, Ev::Val]));
    assert!(ev
        .windows(3)
        .any(|w| w == [Ev::Field("matched_stop"), Ev::Some, Ev::Val]));

    let resp_base = CompletionResponse {
        id: "id".to_string(),
        object: "text_completion".to_string(),
        created: 1,
        model: "m".to_string(),
        choices: vec![],
        usage: None,
        system_fingerprint: None,
    };
    assert_eq!(
        record(&resp_base),
        vec![
            Ev::StructStart("CompletionResponse", 5),
            Ev::Field("id"),
            Ev::Val,
            Ev::Field("object"),
            Ev::Val,
            Ev::Field("created"),
            Ev::Val,
            Ev::Field("model"),
            Ev::Val,
            Ev::Field("choices"),
            Ev::Skip("usage"),
            Ev::Skip("system_fingerprint"),
            Ev::StructEnd,
        ]
    );
    let ev = record(&CompletionResponse {
        usage: Some(usage.clone()),
        ..resp_base.clone()
    });
    assert_eq!(ev[0], Ev::StructStart("CompletionResponse", 6));
    assert!(ev
        .windows(3)
        .any(|w| w == [Ev::Field("usage"), Ev::Some, Ev::StructStart("Usage", 3)]));
    assert!(ev.contains(&Ev::Skip("system_fingerprint")));
    let ev = record(&CompletionResponse {
        system_fingerprint: Some("fp".to_string()),
        ..resp_base.clone()
    });
    assert_eq!(ev[0], Ev::StructStart("CompletionResponse", 6));
    assert!(ev.contains(&Ev::Skip("usage")));
    assert!(ev
        .windows(3)
        .any(|w| w == [Ev::Field("system_fingerprint"), Ev::Some, Ev::Val]));
    let ev = record(&CompletionResponse {
        usage: Some(usage.clone()),
        system_fingerprint: Some("fp".to_string()),
        ..resp_base
    });
    assert_eq!(ev[0], Ev::StructStart("CompletionResponse", 7));
    assert!(!ev.contains(&Ev::Skip("usage")));
    assert!(!ev.contains(&Ev::Skip("system_fingerprint")));

    let min_sch = CompletionStreamChoice {
        text: "a".to_string(),
        index: 0,
        logprobs: None,
        finish_reason: None,
    };
    assert_eq!(
        record(&min_sch),
        vec![
            Ev::StructStart("CompletionStreamChoice", 4),
            Ev::Field("text"),
            Ev::Val,
            Ev::Field("index"),
            Ev::Val,
            Ev::Field("logprobs"),
            Ev::None,
            Ev::Field("finish_reason"),
            Ev::None,
            Ev::StructEnd,
        ]
    );
    let ev = record(&CompletionStreamChoice {
        text: "a".to_string(),
        index: 0,
        logprobs: Some(lp),
        finish_reason: Some("length".to_string()),
    });
    assert_eq!(ev[0], Ev::StructStart("CompletionStreamChoice", 4));
    assert!(ev.windows(3).any(|w| w
        == [
            Ev::Field("logprobs"),
            Ev::Some,
            Ev::StructStart("LogProbs", 4)
        ]));
    assert!(ev
        .windows(3)
        .any(|w| w == [Ev::Field("finish_reason"), Ev::Some, Ev::Val]));

    let chunk_base = CompletionStreamResponse {
        id: "id".to_string(),
        object: "text_completion".to_string(),
        created: 1,
        choices: vec![],
        model: "m".to_string(),
        system_fingerprint: None,
        usage: None,
    };
    assert_eq!(
        record(&chunk_base),
        vec![
            Ev::StructStart("CompletionStreamResponse", 5),
            Ev::Field("id"),
            Ev::Val,
            Ev::Field("object"),
            Ev::Val,
            Ev::Field("created"),
            Ev::Val,
            Ev::Field("choices"),
            Ev::Field("model"),
            Ev::Val,
            Ev::Skip("system_fingerprint"),
            Ev::Skip("usage"),
            Ev::StructEnd,
        ]
    );
    let ev = record(&CompletionStreamResponse {
        system_fingerprint: Some("fp".to_string()),
        ..chunk_base.clone()
    });
    assert_eq!(ev[0], Ev::StructStart("CompletionStreamResponse", 6));
    assert!(ev
        .windows(3)
        .any(|w| w == [Ev::Field("system_fingerprint"), Ev::Some, Ev::Val]));
    assert!(ev.contains(&Ev::Skip("usage")));
    let ev = record(&CompletionStreamResponse {
        usage: Some(usage.clone()),
        ..chunk_base.clone()
    });
    assert_eq!(ev[0], Ev::StructStart("CompletionStreamResponse", 6));
    assert!(ev.contains(&Ev::Skip("system_fingerprint")));
    assert!(ev
        .windows(3)
        .any(|w| w == [Ev::Field("usage"), Ev::Some, Ev::StructStart("Usage", 3)]));
    let ev = record(&CompletionStreamResponse {
        system_fingerprint: Some("fp".to_string()),
        usage: Some(usage),
        ..chunk_base
    });
    assert_eq!(ev[0], Ev::StructStart("CompletionStreamResponse", 7));
    assert!(!ev.contains(&Ev::Skip("system_fingerprint")));
    assert!(!ev.contains(&Ev::Skip("usage")));
}

#[test]
fn completion_response_and_stream_slotted_usage_match_exact_json_and_hr_bin_events() {
    use std::collections::HashMap;

    use serde::{
        ser::{Impossible, SerializeMap, SerializeSeq, SerializeStruct},
        Serialize, Serializer,
    };

    #[derive(Debug, PartialEq)]
    enum Ev {
        I64(i64),
        U32(u32),
        U64(u64),
        F32(u32),
        Str(String),
        None,
        Some,
        Unit,
        SeqStart(Option<usize>),
        SeqEnd,
        MapStart(Option<usize>),
        MapEnd,
        StructStart(&'static str, usize),
        Field(&'static str),
        Skip(&'static str),
        StructEnd,
    }

    #[derive(Debug, PartialEq)]
    struct RecErr(String);
    impl std::fmt::Display for RecErr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for RecErr {}
    impl serde::ser::Error for RecErr {
        fn custom<T: std::fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct Rec {
        hr: bool,
        events: Vec<Ev>,
    }
    impl Rec {
        fn record<T: Serialize>(value: &T, hr: bool) -> Result<Vec<Ev>, RecErr> {
            let mut rec = Self {
                hr,
                events: Vec::new(),
            };
            value.serialize(&mut rec)?;
            Ok(rec.events)
        }
    }
    impl<'a> Serializer for &'a mut Rec {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = &'a mut Rec;
        type SerializeTuple = Impossible<(), RecErr>;
        type SerializeTupleStruct = Impossible<(), RecErr>;
        type SerializeTupleVariant = Impossible<(), RecErr>;
        type SerializeMap = &'a mut Rec;
        type SerializeStruct = &'a mut Rec;
        type SerializeStructVariant = Impossible<(), RecErr>;

        fn is_human_readable(&self) -> bool {
            self.hr
        }
        fn serialize_bool(self, _: bool) -> Result<(), RecErr> {
            Err(RecErr("bool".into()))
        }
        fn serialize_i8(self, _: i8) -> Result<(), RecErr> {
            Err(RecErr("i8".into()))
        }
        fn serialize_i16(self, _: i16) -> Result<(), RecErr> {
            Err(RecErr("i16".into()))
        }
        fn serialize_i32(self, _: i32) -> Result<(), RecErr> {
            Err(RecErr("i32".into()))
        }
        fn serialize_i64(self, v: i64) -> Result<(), RecErr> {
            self.events.push(Ev::I64(v));
            Ok(())
        }
        fn serialize_u8(self, _: u8) -> Result<(), RecErr> {
            Err(RecErr("u8".into()))
        }
        fn serialize_u16(self, _: u16) -> Result<(), RecErr> {
            Err(RecErr("u16".into()))
        }
        fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
            self.events.push(Ev::U32(v));
            Ok(())
        }
        fn serialize_u64(self, v: u64) -> Result<(), RecErr> {
            self.events.push(Ev::U64(v));
            Ok(())
        }
        fn serialize_f32(self, v: f32) -> Result<(), RecErr> {
            self.events.push(Ev::F32(v.to_bits()));
            Ok(())
        }
        fn serialize_f64(self, _: f64) -> Result<(), RecErr> {
            Err(RecErr("f64".into()))
        }
        fn serialize_char(self, _: char) -> Result<(), RecErr> {
            Err(RecErr("char".into()))
        }
        fn serialize_str(self, v: &str) -> Result<(), RecErr> {
            self.events.push(Ev::Str(v.to_owned()));
            Ok(())
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), RecErr> {
            Err(RecErr("bytes".into()))
        }
        fn serialize_none(self) -> Result<(), RecErr> {
            self.events.push(Ev::None);
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), RecErr> {
            self.events.push(Ev::Some);
            v.serialize(self)
        }
        fn serialize_unit(self) -> Result<(), RecErr> {
            self.events.push(Ev::Unit);
            Ok(())
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecErr> {
            Err(RecErr("unit_struct".into()))
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), RecErr> {
            Err(RecErr("unit_variant".into()))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<(), RecErr> {
            Err(RecErr("newtype_struct".into()))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<(), RecErr> {
            Err(RecErr("newtype_variant".into()))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, RecErr> {
            self.events.push(Ev::SeqStart(len));
            Ok(self)
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, RecErr> {
            Err(RecErr("tuple".into()))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, RecErr> {
            Err(RecErr("tuple_struct".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, RecErr> {
            Err(RecErr("tuple_variant".into()))
        }
        fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, RecErr> {
            self.events.push(Ev::MapStart(len));
            Ok(self)
        }
        fn serialize_struct(
            self,
            name: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStruct, RecErr> {
            self.events.push(Ev::StructStart(name, len));
            Ok(self)
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, RecErr> {
            Err(RecErr("struct_variant".into()))
        }
    }
    impl SerializeSeq for &mut Rec {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut **self)
        }
        fn end(self) -> Result<(), RecErr> {
            self.events.push(Ev::SeqEnd);
            Ok(())
        }
    }
    impl SerializeMap for &mut Rec {
        type Ok = ();
        type Error = RecErr;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
            k.serialize(&mut **self)
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut **self)
        }
        fn end(self) -> Result<(), RecErr> {
            self.events.push(Ev::MapEnd);
            Ok(())
        }
    }
    impl SerializeStruct for &mut Rec {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.events.push(Ev::Field(key));
            v.serialize(&mut **self)
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.events.push(Ev::Skip(key));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            self.events.push(Ev::StructEnd);
            Ok(())
        }
    }

    let full_usage = Usage {
        prompt_tokens: 64,
        completion_tokens: 16,
        total_tokens: 80,
        prompt_tokens_details: Some(PromptTokenUsageInfo {
            cached_tokens: 32,
            audio_tokens: None,
            text_tokens: None,
            image_tokens: None,
            cache_write_tokens: None,
        }),
        completion_tokens_details: Some(CompletionTokensDetails {
            reasoning_tokens: Some(8),
            audio_tokens: None,
            accepted_prediction_tokens: None,
            rejected_prediction_tokens: None,
            text_tokens: None,
        }),
    };
    let lp = LogProbs {
        tokens: vec!["hi".into()],
        token_logprobs: vec![Some(-0.25)],
        top_logprobs: vec![Some(HashMap::from([("hi".into(), -0.25)]))],
        text_offset: vec![0],
    };

    let resp = CompletionResponse {
        id: "cmpl-9".into(),
        object: "text_completion".into(),
        created: 42,
        model: "m".into(),
        choices: vec![CompletionChoice {
            text: "hi".into(),
            index: 0,
            logprobs: Some(lp.clone()),
            finish_reason: Some("stop".into()),
            matched_stop: Some(json!(128)),
        }],
        usage: Some(full_usage.clone()),
        system_fingerprint: Some("fp-1".into()),
    };
    let expected_resp_json = concat!(
        r#"{"id":"cmpl-9","object":"text_completion","created":42,"model":"m","choices":["#,
        r#"{"text":"hi","index":0,"logprobs":{"tokens":["hi"],"token_logprobs":[-0.25],"top_logprobs":[{"hi":-0.25}],"text_offset":[0]},"finish_reason":"stop","matched_stop":128}"#,
        r#"],"usage":{"prompt_tokens":64,"completion_tokens":16,"total_tokens":80,"prompt_tokens_details":{"cached_tokens":32},"completion_tokens_details":{"reasoning_tokens":8}},"system_fingerprint":"fp-1"}"#
    );
    let resp_wire = serde_json::to_string(&resp).unwrap();
    assert_eq!(resp_wire, expected_resp_json);
    assert_eq!(serde_json::to_vec(&resp).unwrap(), resp_wire.as_bytes());
    assert_eq!(
        serde_json::to_value(&resp).unwrap(),
        serde_json::from_str::<Value>(expected_resp_json).unwrap()
    );
    let resp_back: CompletionResponse = serde_json::from_str(&resp_wire).unwrap();
    assert_eq!(
        serde_json::to_string(&resp_back).unwrap(),
        expected_resp_json
    );
    assert_eq!(Rec::record(&resp, true), Rec::record(&resp, false));
    let resp_events = Rec::record(&resp, true).unwrap();
    assert!(resp_events.windows(4).any(|w| w
        == [
            Ev::Field("usage"),
            Ev::Some,
            Ev::StructStart("Usage", 5),
            Ev::Field("prompt_tokens"),
        ]));

    let chunk = CompletionStreamResponse {
        id: "cmpl-9".into(),
        object: "text_completion".into(),
        created: 42,
        choices: vec![CompletionStreamChoice {
            text: "hi".into(),
            index: 0,
            logprobs: Some(lp),
            finish_reason: Some("stop".into()),
        }],
        model: "m".into(),
        system_fingerprint: Some("fp-1".into()),
        usage: Some(full_usage),
    };
    let expected_chunk_json = concat!(
        r#"{"id":"cmpl-9","object":"text_completion","created":42,"choices":["#,
        r#"{"text":"hi","index":0,"logprobs":{"tokens":["hi"],"token_logprobs":[-0.25],"top_logprobs":[{"hi":-0.25}],"text_offset":[0]},"finish_reason":"stop"}"#,
        r#"],"model":"m","system_fingerprint":"fp-1","usage":{"prompt_tokens":64,"completion_tokens":16,"total_tokens":80,"prompt_tokens_details":{"cached_tokens":32},"completion_tokens_details":{"reasoning_tokens":8}}}"#
    );
    let chunk_wire = serde_json::to_string(&chunk).unwrap();
    assert_eq!(chunk_wire, expected_chunk_json);
    assert_eq!(serde_json::to_vec(&chunk).unwrap(), chunk_wire.as_bytes());
    assert_eq!(
        serde_json::to_value(&chunk).unwrap(),
        serde_json::from_str::<Value>(expected_chunk_json).unwrap()
    );
    let chunk_back: CompletionStreamResponse = serde_json::from_str(&chunk_wire).unwrap();
    assert_eq!(
        serde_json::to_string(&chunk_back).unwrap(),
        expected_chunk_json
    );
    assert_eq!(Rec::record(&chunk, true), Rec::record(&chunk, false));
    let chunk_events = Rec::record(&chunk, true).unwrap();
    assert!(chunk_events.windows(4).any(|w| w
        == [
            Ev::Field("usage"),
            Ev::Some,
            Ev::StructStart("Usage", 5),
            Ev::Field("prompt_tokens"),
        ]));
}

#[test]
fn completion_request_in_place_seed_preserves_hot_keys_nulls_escaped_keys_and_errors() {
    // Escaped hot and unknown keys decode through `FastCompletionKeySeed::visit_str`,
    // and trailing optional keys through `CompletionRequestKeySeed::visit_str`.
    let escaped = r#"{"\u006dodel":"m","\u0070rompt":"hi","\u006dax_tokens":7,"\u0074emperature":0.5,"\u0078_custom":9,"\u0074op_p":0.9}"#;
    let parsed: CompletionRequest =
        serde_json::from_str(escaped).expect("escaped keys deserialize");
    assert_eq!(parsed.model, "m");
    assert!(matches!(&parsed.prompt, CompletionPrompt::Text(t) if t == "hi"));
    assert_eq!(parsed.max_tokens, Some(7));
    assert_eq!(parsed.temperature, Some(0.5));
    assert_eq!(parsed.top_p, Some(0.9));
    assert_eq!(parsed.other.get("x_custom"), Some(&json!(9)));
    assert!(parsed.skip_special_tokens);
    assert!(!parsed.echo && !parsed.stream && !parsed.no_stop_trim && !parsed.ignore_eos);
    assert!(!parsed.return_hidden_states);

    // Escaped optional key first decodes through `FastCompletionKeySeed::visit_str`.
    let escaped_opt = r#"{"\u006dodel":"m","\u0070rompt":"hi","\u0074op_p":0.9,"\u0078_custom":9}"#;
    let parsed_opt: CompletionRequest =
        serde_json::from_str(escaped_opt).expect("escaped optional-first keys deserialize");
    assert_eq!(parsed_opt.top_p, Some(0.9));
    assert_eq!(parsed_opt.other.get("x_custom"), Some(&json!(9)));

    // Owned `Value` keys exercise `FastCompletionKeySeed::visit_string` and `lookup_optional_or_store_owned_completion_key`.
    let from_val: CompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "prompt": "hi",
        "max_tokens": 7,
        "temperature": 0.5,
        "x_custom": 9,
        "top_p": 0.9
    }))
    .expect("from_value keys deserialize through visit_string");
    assert_eq!(
        serde_json::to_value(&from_val).expect("serialize from_val"),
        serde_json::to_value(&parsed).expect("serialize parsed")
    );

    // Explicit `null` on hot scalar `OptSeed` fields and null-defaulted bools across `from_str` and `from_value`.
    let nulled_str = r#"{"model":"m","prompt":"hi","max_tokens":null,"temperature":null,"echo":null,"stream":null,"no_stop_trim":null,"ignore_eos":null,"return_hidden_states":null,"skip_special_tokens":null}"#;
    let nulled: CompletionRequest = serde_json::from_str(nulled_str).expect("nulled str parses");
    let nulled_val: CompletionRequest =
        serde_json::from_value(serde_json::from_str::<Value>(nulled_str).expect("json value"))
            .expect("nulled value parses");
    for req in [&nulled, &nulled_val] {
        assert_eq!(req.max_tokens, None);
        assert_eq!(req.temperature, None);
        assert!(!req.echo && !req.stream && !req.no_stop_trim && !req.ignore_eos);
        assert!(!req.return_hidden_states);
        assert!(req.skip_special_tokens);
    }

    // Unknown and optional keys before required keys preserve exact ordering and values.
    let reordered = r#"{"ext_first":"v","top_p":0.8,"max_tokens":12,"prompt":"hi","model":"m"}"#;
    let req: CompletionRequest = serde_json::from_str(reordered).expect("reordered keys parse");
    assert_eq!(req.other.get("ext_first"), Some(&json!("v")));
    assert_eq!(req.top_p, Some(0.8));
    assert_eq!(req.max_tokens, Some(12));
    assert_eq!(req.model, "m");

    // Partial-parse, duplicate, missing, and invalid-type errors match serde messages.
    for (body, expected_substr) in [
        ("123", "struct CompletionRequest"),
        ("[]", "struct CompletionRequest"),
        ("null", "struct CompletionRequest"),
        ("{}", "missing field `model`"),
        (r#"{"prompt":"hi"}"#, "missing field `model`"),
        (r#"{"model":"m"}"#, "missing field `prompt`"),
        (
            r#"{"model":"m","model":"m2","prompt":"hi"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","prompt":"hi","prompt":"hi2"}"#,
            "duplicate field `prompt`",
        ),
        (
            r#"{"model":"m","prompt":"hi","max_tokens":1,"max_tokens":2}"#,
            "duplicate field `max_tokens`",
        ),
        (
            r#"{"model":"m","prompt":"hi","temperature":0.5,"temperature":0.7}"#,
            "duplicate field `temperature`",
        ),
        (
            r#"{"model":"m","prompt":"hi","top_p":0.5,"top_p":0.9}"#,
            "duplicate field `top_p`",
        ),
        (
            r#"{"model":"m","prompt":"hi","max_tokens":"bad"}"#,
            "invalid type",
        ),
        (
            r#"{"model":"m","prompt":"hi","max_tokens":-1}"#,
            "invalid value",
        ),
        (
            r#"{"model":"m","prompt":"hi","temperature":"hot"}"#,
            "invalid type",
        ),
    ] {
        let err =
            serde_json::from_str::<CompletionRequest>(body).expect_err("invalid input must error");
        assert!(
            err.to_string().contains(expected_substr),
            "expected `{expected_substr}` in `{err}` for `{body}`"
        );
    }
}
