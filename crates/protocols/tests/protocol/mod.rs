use openai_protocol::chat::ChatCompletionRequest;
use validator::Validate;

mod chat;
mod common;
mod completion;
mod decisions;
mod deepseek_profile;
mod embedding;
mod generate;
mod interactions;
mod kimi_endless;
mod messages;
mod models;
mod provider_ext;
mod realtime_session;
mod rerank;
mod responses;
mod sampling_params;
mod systemone;
mod zai_profile;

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

#[test]
fn error_response_and_tool_call_direct_serialize_preserve_json_serde_events_and_schemas() {
    use std::fmt;

    use openai_protocol::common::{
        ErrorDetail, ErrorResponse, FunctionCallDelta, FunctionCallResponse, ToolCall,
        ToolCallDelta,
    };
    use serde::{
        ser::{self, SerializeStruct, Serializer},
        Serialize,
    };
    use serde_json::{json, Value};

    #[derive(Debug, PartialEq)]
    enum Ev {
        Struct(&'static str, usize),
        Field(&'static str),
        Skip(&'static str),
        End,
        Some,
        None,
        Str(String),
        U32(u32),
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

    struct EventRecorder {
        hr: bool,
        events: Vec<Ev>,
    }

    struct StructRec<'a> {
        rec: &'a mut EventRecorder,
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
            self.rec.events.push(Ev::Field(key));
            value.serialize(&mut *self.rec)
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.rec.events.push(Ev::Skip(key));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            assert_eq!(self.seen, self.expected, "struct len hint mismatch");
            self.rec.events.push(Ev::End);
            Ok(())
        }
    }

    impl<'a> Serializer for &'a mut EventRecorder {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = ser::Impossible<(), RecErr>;
        type SerializeTuple = ser::Impossible<(), RecErr>;
        type SerializeTupleStruct = ser::Impossible<(), RecErr>;
        type SerializeTupleVariant = ser::Impossible<(), RecErr>;
        type SerializeMap = ser::Impossible<(), RecErr>;
        type SerializeStruct = StructRec<'a>;
        type SerializeStructVariant = ser::Impossible<(), RecErr>;

        fn is_human_readable(&self) -> bool {
            self.hr
        }
        fn serialize_bool(self, _: bool) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_i8(self, _: i8) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_i16(self, _: i16) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_i32(self, _: i32) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_i64(self, _: i64) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_u8(self, _: u8) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_u16(self, _: u16) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
            self.events.push(Ev::U32(v));
            Ok(())
        }
        fn serialize_u64(self, _: u64) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_f32(self, _: f32) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_f64(self, _: f64) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_char(self, _: char) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_str(self, v: &str) -> Result<(), RecErr> {
            self.events.push(Ev::Str(v.to_string()));
            Ok(())
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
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
            Err(RecErr("unexpected".into()))
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            v.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            v.serialize(self)
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, RecErr> {
            Err(RecErr("unexpected".into()))
        }
        fn serialize_struct(self, name: &'static str, len: usize) -> Result<StructRec<'a>, RecErr> {
            self.events.push(Ev::Struct(name, len));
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
        ) -> Result<Self::SerializeStructVariant, RecErr> {
            Err(RecErr("unexpected".into()))
        }
    }

    fn record<T: Serialize>(v: &T) -> Vec<Ev> {
        let mut hr = EventRecorder {
            hr: true,
            events: Vec::new(),
        };
        let mut bin = EventRecorder {
            hr: false,
            events: Vec::new(),
        };
        v.serialize(&mut hr).expect("hr serialize");
        v.serialize(&mut bin).expect("bin serialize");
        assert_eq!(hr.events, bin.events);
        hr.events
    }

    fn assert_json<T: Serialize + serde::de::DeserializeOwned>(v: &T, expected: &str) {
        let s = serde_json::to_string(v).unwrap();
        assert_eq!(s, expected);
        assert_eq!(serde_json::to_vec(v).unwrap(), s.as_bytes());
        let val: Value = serde_json::from_str(expected).unwrap();
        assert_eq!(
            serde_json::to_string_pretty(v).unwrap(),
            serde_json::to_string_pretty(&val).unwrap()
        );
        assert_eq!(serde_json::to_value(v).unwrap(), val);
        let rt: T = serde_json::from_str(&s).unwrap();
        assert_eq!(serde_json::to_string(&rt).unwrap(), s);
    }

    // ErrorDetail & ErrorResponse across all 4 (param, code) bitmasks.
    for (param, code, expected_detail, expected_len) in [
        (
            None,
            None,
            r#"{"message":"bad \"json\"\n","type":"invalid_request_error"}"#,
            2,
        ),
        (
            Some("messages".to_string()),
            None,
            r#"{"message":"bad \"json\"\n","type":"invalid_request_error","param":"messages"}"#,
            3,
        ),
        (
            None,
            Some("invalid_json".to_string()),
            r#"{"message":"bad \"json\"\n","type":"invalid_request_error","code":"invalid_json"}"#,
            3,
        ),
        (
            Some("messages".to_string()),
            Some("invalid_json".to_string()),
            r#"{"message":"bad \"json\"\n","type":"invalid_request_error","param":"messages","code":"invalid_json"}"#,
            4,
        ),
    ] {
        let detail = ErrorDetail {
            message: "bad \"json\"\n".to_string(),
            error_type: "invalid_request_error".to_string(),
            param: param.clone(),
            code: code.clone(),
        };
        assert_json(&detail, expected_detail);
        let resp = ErrorResponse {
            error: detail.clone(),
        };
        assert_json(&resp, &format!(r#"{{"error":{expected_detail}}}"#));
        let mut expected_ev = vec![
            Ev::Struct("ErrorResponse", 1),
            Ev::Field("error"),
            Ev::Struct("ErrorDetail", expected_len),
            Ev::Field("message"),
            Ev::Str("bad \"json\"\n".into()),
            Ev::Field("type"),
            Ev::Str("invalid_request_error".into()),
        ];
        if let Some(p) = param {
            expected_ev.extend([Ev::Field("param"), Ev::Some, Ev::Str(p)]);
        } else {
            expected_ev.push(Ev::Skip("param"));
        }
        if let Some(c) = code {
            expected_ev.extend([Ev::Field("code"), Ev::Some, Ev::Str(c)]);
        } else {
            expected_ev.push(Ev::Skip("code"));
        }
        expected_ev.extend([Ev::End, Ev::End]);
        assert_eq!(record(&resp), expected_ev);
    }

    // ToolCall & FunctionCallResponse (arguments is always present: null or string).
    let tc_none = ToolCall {
        id: "call_0".into(),
        tool_type: "function".into(),
        function: FunctionCallResponse {
            name: "ping".into(),
            arguments: None,
        },
    };
    assert_json(
        &tc_none,
        r#"{"id":"call_0","type":"function","function":{"name":"ping","arguments":null}}"#,
    );
    assert_eq!(
        record(&tc_none),
        vec![
            Ev::Struct("ToolCall", 3),
            Ev::Field("id"),
            Ev::Str("call_0".into()),
            Ev::Field("type"),
            Ev::Str("function".into()),
            Ev::Field("function"),
            Ev::Struct("FunctionCallResponse", 2),
            Ev::Field("name"),
            Ev::Str("ping".into()),
            Ev::Field("arguments"),
            Ev::None,
            Ev::End,
            Ev::End,
        ]
    );
    let tc_some = ToolCall {
        id: "call_1".into(),
        tool_type: "function".into(),
        function: FunctionCallResponse {
            name: "get_weather".into(),
            arguments: Some(r#"{"city":"NYC"}"#.into()),
        },
    };
    assert_json(
        &tc_some,
        r#"{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"NYC\"}"}}"#,
    );
    assert_eq!(
        record(&tc_some),
        vec![
            Ev::Struct("ToolCall", 3),
            Ev::Field("id"),
            Ev::Str("call_1".into()),
            Ev::Field("type"),
            Ev::Str("function".into()),
            Ev::Field("function"),
            Ev::Struct("FunctionCallResponse", 2),
            Ev::Field("name"),
            Ev::Str("get_weather".into()),
            Ev::Field("arguments"),
            Ev::Some,
            Ev::Str(r#"{"city":"NYC"}"#.into()),
            Ev::End,
            Ev::End,
        ]
    );

    // ToolCallDelta & FunctionCallDelta (empty, partial, and full shapes).
    let tcd_min = ToolCallDelta {
        index: 0,
        id: None,
        tool_type: None,
        function: None,
    };
    assert_json(&tcd_min, r#"{"index":0}"#);
    assert_eq!(
        record(&tcd_min),
        vec![
            Ev::Struct("ToolCallDelta", 1),
            Ev::Field("index"),
            Ev::U32(0),
            Ev::Skip("id"),
            Ev::Skip("type"),
            Ev::Skip("function"),
            Ev::End,
        ]
    );
    let fcd_empty = FunctionCallDelta {
        name: None,
        arguments: None,
    };
    assert_json(&fcd_empty, r"{}");
    assert_eq!(
        record(&fcd_empty),
        vec![
            Ev::Struct("FunctionCallDelta", 0),
            Ev::Skip("name"),
            Ev::Skip("arguments"),
            Ev::End,
        ]
    );
    let fcd_name_only = FunctionCallDelta {
        name: Some("lookup".into()),
        arguments: None,
    };
    assert_json(&fcd_name_only, r#"{"name":"lookup"}"#);
    assert_eq!(
        record(&fcd_name_only),
        vec![
            Ev::Struct("FunctionCallDelta", 1),
            Ev::Field("name"),
            Ev::Some,
            Ev::Str("lookup".into()),
            Ev::Skip("arguments"),
            Ev::End,
        ]
    );
    let tcd_fn_args_only = ToolCallDelta {
        index: 1,
        id: None,
        tool_type: None,
        function: Some(FunctionCallDelta {
            name: None,
            arguments: Some("{\"q\":1}".into()),
        }),
    };
    assert_json(
        &tcd_fn_args_only,
        r#"{"index":1,"function":{"arguments":"{\"q\":1}"}}"#,
    );
    assert_eq!(
        record(&tcd_fn_args_only),
        vec![
            Ev::Struct("ToolCallDelta", 2),
            Ev::Field("index"),
            Ev::U32(1),
            Ev::Skip("id"),
            Ev::Skip("type"),
            Ev::Field("function"),
            Ev::Some,
            Ev::Struct("FunctionCallDelta", 1),
            Ev::Skip("name"),
            Ev::Field("arguments"),
            Ev::Some,
            Ev::Str("{\"q\":1}".into()),
            Ev::End,
            Ev::End,
        ]
    );
    let tcd_id_only = ToolCallDelta {
        index: 3,
        id: Some("call_3".into()),
        tool_type: None,
        function: None,
    };
    assert_json(&tcd_id_only, r#"{"index":3,"id":"call_3"}"#);
    assert_eq!(
        record(&tcd_id_only),
        vec![
            Ev::Struct("ToolCallDelta", 2),
            Ev::Field("index"),
            Ev::U32(3),
            Ev::Field("id"),
            Ev::Some,
            Ev::Str("call_3".into()),
            Ev::Skip("type"),
            Ev::Skip("function"),
            Ev::End,
        ]
    );
    let tcd_id_type_only = ToolCallDelta {
        index: 4,
        id: Some("call_4".into()),
        tool_type: Some("function".into()),
        function: None,
    };
    assert_json(
        &tcd_id_type_only,
        r#"{"index":4,"id":"call_4","type":"function"}"#,
    );
    assert_eq!(
        record(&tcd_id_type_only),
        vec![
            Ev::Struct("ToolCallDelta", 3),
            Ev::Field("index"),
            Ev::U32(4),
            Ev::Field("id"),
            Ev::Some,
            Ev::Str("call_4".into()),
            Ev::Field("type"),
            Ev::Some,
            Ev::Str("function".into()),
            Ev::Skip("function"),
            Ev::End,
        ]
    );
    let tcd_full = ToolCallDelta {
        index: 2,
        id: Some("call_2".into()),
        tool_type: Some("function".into()),
        function: Some(FunctionCallDelta {
            name: Some("search".into()),
            arguments: Some("{\"q\":1}".into()),
        }),
    };
    assert_json(
        &tcd_full,
        r#"{"index":2,"id":"call_2","type":"function","function":{"name":"search","arguments":"{\"q\":1}"}}"#,
    );
    assert_eq!(
        record(&tcd_full),
        vec![
            Ev::Struct("ToolCallDelta", 4),
            Ev::Field("index"),
            Ev::U32(2),
            Ev::Field("id"),
            Ev::Some,
            Ev::Str("call_2".into()),
            Ev::Field("type"),
            Ev::Some,
            Ev::Str("function".into()),
            Ev::Field("function"),
            Ev::Some,
            Ev::Struct("FunctionCallDelta", 2),
            Ev::Field("name"),
            Ev::Some,
            Ev::Str("search".into()),
            Ev::Field("arguments"),
            Ev::Some,
            Ev::Str("{\"q\":1}".into()),
            Ev::End,
            Ev::End,
        ]
    );

    // Schema required/optional sets hold across all six structs (skip_serializing_none on ErrorDetail, ToolCallDelta, FunctionCallDelta).
    for (schema, req_keys, opt_keys) in [
        (
            serde_json::to_value(schemars::schema_for!(ErrorResponse)).unwrap(),
            &["error"][..],
            &[][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(ErrorDetail)).unwrap(),
            &["message", "type"][..],
            &["param", "code"][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(ToolCall)).unwrap(),
            &["id", "type", "function"][..],
            &[][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(FunctionCallResponse)).unwrap(),
            &["name"][..],
            &["arguments"][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(ToolCallDelta)).unwrap(),
            &["index"][..],
            &["id", "type", "function"][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(FunctionCallDelta)).unwrap(),
            &[][..],
            &["name", "arguments"][..],
        ),
    ] {
        let req = schema
            .get("required")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for k in req_keys {
            assert!(req.contains(&json!(k)), "missing required {k}");
        }
        for k in opt_keys {
            assert!(!req.contains(&json!(k)), "unexpected required {k}");
        }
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
