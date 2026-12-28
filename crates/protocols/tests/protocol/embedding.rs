use openai_protocol::{
    classify::{ClassifyData, ClassifyRequest, ClassifyResponse},
    common::{PromptTokenUsageInfo, UsageInfo},
    embedding::{Embedding, EmbeddingObject, EmbeddingRequest, EmbeddingResponse},
};
use serde::{
    ser::{Impossible, SerializeSeq, SerializeStruct},
    Serialize, Serializer,
};
use serde_json::{json, Value};
use validator::{Validate, ValidateArgs};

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
        serde_json::to_value(&answer.usage).expect("usage serializes"),
        json!({"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}),
        "a usage is written as before"
    );
}

#[derive(Debug, PartialEq)]
enum SerEvent {
    U32(u32),
    U64(u64),
    F32(u32),
    Str(String),
    None,
    Some,
    StartSeq(Option<usize>),
    EndSeq,
    StartStruct(&'static str, usize),
    Field(&'static str),
    SkipField(&'static str),
    EndStruct,
}

#[derive(Debug)]
struct RecordError(String);

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RecordError {}

impl serde::ser::Error for RecordError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct EventRecorder(Vec<SerEvent>);

impl EventRecorder {
    fn record<T: Serialize>(value: &T) -> Vec<SerEvent> {
        let mut recorder = Self(Vec::new());
        assert_eq!(value.serialize(&mut recorder).err().map(|e| e.0), None);
        recorder.0
    }
}

impl<'a> Serializer for &'a mut EventRecorder {
    type Ok = ();
    type Error = RecordError;
    type SerializeSeq = &'a mut EventRecorder;
    type SerializeTuple = Impossible<(), RecordError>;
    type SerializeTupleStruct = Impossible<(), RecordError>;
    type SerializeTupleVariant = Impossible<(), RecordError>;
    type SerializeMap = Impossible<(), RecordError>;
    type SerializeStruct = &'a mut EventRecorder;
    type SerializeStructVariant = Impossible<(), RecordError>;

    fn serialize_bool(self, _: bool) -> Result<(), RecordError> {
        Err(RecordError("unexpected bool".into()))
    }
    fn serialize_i8(self, _: i8) -> Result<(), RecordError> {
        Err(RecordError("unexpected i8".into()))
    }
    fn serialize_i16(self, _: i16) -> Result<(), RecordError> {
        Err(RecordError("unexpected i16".into()))
    }
    fn serialize_i32(self, _: i32) -> Result<(), RecordError> {
        Err(RecordError("unexpected i32".into()))
    }
    fn serialize_i64(self, _: i64) -> Result<(), RecordError> {
        Err(RecordError("unexpected i64".into()))
    }
    fn serialize_u8(self, _: u8) -> Result<(), RecordError> {
        Err(RecordError("unexpected u8".into()))
    }
    fn serialize_u16(self, _: u16) -> Result<(), RecordError> {
        Err(RecordError("unexpected u16".into()))
    }
    fn serialize_u32(self, v: u32) -> Result<(), RecordError> {
        self.0.push(SerEvent::U32(v));
        Ok(())
    }
    fn serialize_u64(self, v: u64) -> Result<(), RecordError> {
        self.0.push(SerEvent::U64(v));
        Ok(())
    }
    fn serialize_f32(self, v: f32) -> Result<(), RecordError> {
        self.0.push(SerEvent::F32(v.to_bits()));
        Ok(())
    }
    fn serialize_f64(self, _: f64) -> Result<(), RecordError> {
        Err(RecordError("unexpected f64".into()))
    }
    fn serialize_char(self, _: char) -> Result<(), RecordError> {
        Err(RecordError("unexpected char".into()))
    }
    fn serialize_str(self, v: &str) -> Result<(), RecordError> {
        self.0.push(SerEvent::Str(v.to_owned()));
        Ok(())
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), RecordError> {
        Err(RecordError("unexpected bytes".into()))
    }
    fn serialize_none(self) -> Result<(), RecordError> {
        self.0.push(SerEvent::None);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), RecordError> {
        self.0.push(SerEvent::Some);
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), RecordError> {
        Err(RecordError("unexpected unit".into()))
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecordError> {
        Err(RecordError("unexpected unit_struct".into()))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<(), RecordError> {
        Err(RecordError("unexpected unit_variant".into()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<(), RecordError> {
        Err(RecordError("unexpected newtype_struct".into()))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<(), RecordError> {
        Err(RecordError("unexpected newtype_variant".into()))
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, RecordError> {
        self.0.push(SerEvent::StartSeq(len));
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, RecordError> {
        Err(RecordError("unexpected tuple".into()))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, RecordError> {
        Err(RecordError("unexpected tuple_struct".into()))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, RecordError> {
        Err(RecordError("unexpected tuple_variant".into()))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, RecordError> {
        Err(RecordError("unexpected map".into()))
    }
    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, RecordError> {
        self.0.push(SerEvent::StartStruct(name, len));
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, RecordError> {
        Err(RecordError("unexpected struct_variant".into()))
    }
}

impl SerializeSeq for &mut EventRecorder {
    type Ok = ();
    type Error = RecordError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), RecordError> {
        value.serialize(&mut **self)
    }

    fn end(self) -> Result<(), RecordError> {
        self.0.push(SerEvent::EndSeq);
        Ok(())
    }
}

impl SerializeStruct for &mut EventRecorder {
    type Ok = ();
    type Error = RecordError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), RecordError> {
        self.0.push(SerEvent::Field(key));
        value.serialize(&mut **self)
    }

    fn skip_field(&mut self, key: &'static str) -> Result<(), RecordError> {
        self.0.push(SerEvent::SkipField(key));
        Ok(())
    }

    fn end(self) -> Result<(), RecordError> {
        self.0.push(SerEvent::EndStruct);
        Ok(())
    }
}

#[test]
fn embedding_request_custom_deserialize_and_validate_cover_all_fields_and_errors() {
    let full = r#"{
        "z_ext": 1,
        "a_ext": "keep",
        "z_ext": 2,
        "rid": "rid-1",
        "dimensions": 128,
        "user": "u-1",
        "encoding_format": "base64",
        "input": ["alpha", "beta"],
        "model": "emb-m"
    }"#;
    let req: EmbeddingRequest = serde_json::from_str(full).expect("full embedding request parses");
    assert_eq!(req.model, "emb-m");
    assert_eq!(req.input, json!(["alpha", "beta"]));
    assert_eq!(req.encoding_format.as_deref(), Some("base64"));
    assert_eq!(req.user.as_deref(), Some("u-1"));
    assert_eq!(req.dimensions, Some(128));
    assert_eq!(req.rid.as_deref(), Some("rid-1"));
    let keys: Vec<&str> = req.other.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["z_ext", "a_ext"]);
    assert_eq!(req.other["z_ext"], json!(2));
    assert_eq!(req.other["a_ext"], json!("keep"));
    assert!(req.validate().is_ok());
    assert!(req.validate_with_args(()).is_ok());

    let from_val: EmbeddingRequest =
        serde_json::from_value(serde_json::from_str::<Value>(full).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_string(&from_val).unwrap(),
        serde_json::to_string(&req).unwrap()
    );

    let nulls: EmbeddingRequest = serde_json::from_str(
        r#"{"\u006dodel":"m","\u0069nput":"hi","encoding_format":null,"user":null,"dimensions":null,"rid":null}"#,
    )
    .expect("null optionals and escaped keys parse");
    assert_eq!(nulls.model, "m");
    assert_eq!(nulls.input, json!("hi"));
    assert_eq!(nulls.encoding_format, None);
    assert_eq!(nulls.user, None);
    assert_eq!(nulls.dimensions, None);
    assert_eq!(nulls.rid, None);
    assert!(nulls.other.is_empty());
    assert!(nulls.validate().is_ok());
    assert!(nulls.validate_with_args(()).is_ok());

    for input_json in [
        r#""hello""#,
        r#"["a","b"]"#,
        "[1,2,3]",
        "[[1,2],[3]]",
        r#"[{"text":"a"}]"#,
    ] {
        let body = format!(r#"{{"model":"m","input":{input_json}}}"#);
        let parsed: EmbeddingRequest = serde_json::from_str(&body).unwrap();
        assert!(parsed.validate().is_ok(), "{body}");
        assert!(parsed.validate_with_args(()).is_ok(), "{body}");
    }

    let both_bad: EmbeddingRequest =
        serde_json::from_str(r#"{"model":"m","input":"","dimensions":0}"#).unwrap();
    let errs = both_bad
        .validate()
        .expect_err("empty input and dims 0 fail");
    let errs_args = both_bad
        .validate_with_args(())
        .expect_err("validate_with_args matches validate");
    assert_eq!(errs.field_errors(), errs_args.field_errors());
    let fields = errs.field_errors();
    assert_eq!(fields["input"][0].code.as_ref(), "empty_input");
    assert_eq!(fields["input"][0].params["value"], json!(""));
    assert_eq!(fields["dimensions"][0].code.as_ref(), "range");
    assert_eq!(fields["dimensions"][0].params["min"], json!(1));
    assert_eq!(fields["dimensions"][0].params["value"], json!(0));

    for (body, expected) in [
        ("{}", "missing field `model`"),
        (r#"{"model":"m"}"#, "missing field `input`"),
        (r#"{"user":"u","model":"m"}"#, "missing field `input`"),
        (r#"{"user":"u"}"#, "missing field `model`"),
        (r#"["m","hi"]"#, "expected struct EmbeddingRequest"),
        ("123", "expected struct EmbeddingRequest"),
        (
            r#"{"model":"m","model":"m2","input":"hi"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","user":"u","model":"m2","input":"hi"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","input":"a","input":"b"}"#,
            "duplicate field `input`",
        ),
        (
            r#"{"model":"m","input":null,"user":"u","input":"b"}"#,
            "duplicate field `input`",
        ),
        (
            r#"{"model":"m","input":"hi","encoding_format":null,"encoding_format":"float"}"#,
            "duplicate field `encoding_format`",
        ),
        (
            r#"{"model":"m","input":"hi","encoding_format":null,"user":"u","encoding_format":"float"}"#,
            "duplicate field `encoding_format`",
        ),
        (
            r#"{"model":"m","input":"hi","dimensions":null,"dimensions":4}"#,
            "duplicate field `dimensions`",
        ),
        (
            r#"{"model":"m","input":"hi","user":null,"user":"u"}"#,
            "duplicate field `user`",
        ),
        (
            r#"{"model":"m","input":"hi","rid":null,"rid":"r"}"#,
            "duplicate field `rid`",
        ),
    ] {
        let err = serde_json::from_str::<EmbeddingRequest>(body)
            .expect_err(body)
            .to_string();
        assert!(err.contains(expected), "{body}: {err}");
    }
}

#[test]
fn embedding_response_direct_serialize_matches_wire_layout_and_serde_events() {
    let mixed = EmbeddingResponse {
        object: "list".to_string(),
        data: vec![
            EmbeddingObject {
                object: "embedding".to_string(),
                embedding: Embedding::Floats(vec![0.5, -0.25]),
                index: 0,
            },
            EmbeddingObject {
                object: "embedding".to_string(),
                embedding: Embedding::Base64("AAAAPw==".to_string()),
                index: 1,
            },
        ],
        model: "embed-\"m\"\n".to_string(),
        usage: UsageInfo {
            prompt_tokens: 16,
            completion_tokens: 0,
            total_tokens: 16,
            reasoning_tokens: Some(2),
            prompt_tokens_details: Some(PromptTokenUsageInfo {
                cached_tokens: 4,
                audio_tokens: None,
                text_tokens: Some(12),
                image_tokens: None,
                cache_write_tokens: None,
            }),
        },
    };

    let expected_json = r#"{"object":"list","data":[{"object":"embedding","embedding":[0.5,-0.25],"index":0},{"object":"embedding","embedding":"AAAAPw==","index":1}],"model":"embed-\"m\"\n","usage":{"prompt_tokens":16,"completion_tokens":0,"total_tokens":16,"reasoning_tokens":2,"prompt_tokens_details":{"cached_tokens":4,"text_tokens":12}}}"#;
    let compact = serde_json::to_string(&mixed).expect("embedding response serializes to string");
    assert_eq!(compact, expected_json);
    assert_eq!(
        serde_json::to_vec(&mixed).expect("embedding response serializes to vec"),
        expected_json.as_bytes()
    );
    let expected_value: Value =
        serde_json::from_str(expected_json).expect("expected embedding JSON parses");
    assert_eq!(
        serde_json::to_value(&mixed).expect("embedding response serializes to value"),
        expected_value
    );
    let pretty =
        serde_json::to_string_pretty(&mixed).expect("embedding response serializes pretty");
    assert_eq!(
        serde_json::from_str::<Value>(&pretty).expect("pretty embedding JSON parses"),
        expected_value
    );
    let roundtrip: EmbeddingResponse =
        serde_json::from_str(&compact).expect("embedding response round-trips");
    assert_eq!(
        serde_json::to_string(&roundtrip).expect("round-tripped embedding serializes"),
        expected_json
    );

    let events = EventRecorder::record(&mixed);
    assert_eq!(
        events,
        vec![
            SerEvent::StartStruct("EmbeddingResponse", 4),
            SerEvent::Field("object"),
            SerEvent::Str("list".to_string()),
            SerEvent::Field("data"),
            SerEvent::StartSeq(Some(2)),
            SerEvent::StartStruct("EmbeddingObject", 3),
            SerEvent::Field("object"),
            SerEvent::Str("embedding".to_string()),
            SerEvent::Field("embedding"),
            SerEvent::StartSeq(Some(2)),
            SerEvent::F32(0.5_f32.to_bits()),
            SerEvent::F32((-0.25_f32).to_bits()),
            SerEvent::EndSeq,
            SerEvent::Field("index"),
            SerEvent::U32(0),
            SerEvent::EndStruct,
            SerEvent::StartStruct("EmbeddingObject", 3),
            SerEvent::Field("object"),
            SerEvent::Str("embedding".to_string()),
            SerEvent::Field("embedding"),
            SerEvent::Str("AAAAPw==".to_string()),
            SerEvent::Field("index"),
            SerEvent::U32(1),
            SerEvent::EndStruct,
            SerEvent::EndSeq,
            SerEvent::Field("model"),
            SerEvent::Str("embed-\"m\"\n".to_string()),
            SerEvent::Field("usage"),
            SerEvent::StartStruct("UsageInfo", 5),
            SerEvent::Field("prompt_tokens"),
            SerEvent::U32(16),
            SerEvent::Field("completion_tokens"),
            SerEvent::U32(0),
            SerEvent::Field("total_tokens"),
            SerEvent::U32(16),
            SerEvent::Field("reasoning_tokens"),
            SerEvent::Some,
            SerEvent::U32(2),
            SerEvent::Field("prompt_tokens_details"),
            SerEvent::Some,
            SerEvent::StartStruct("PromptTokenUsageInfo", 2),
            SerEvent::Field("cached_tokens"),
            SerEvent::U32(4),
            SerEvent::SkipField("audio_tokens"),
            SerEvent::Field("text_tokens"),
            SerEvent::Some,
            SerEvent::U32(12),
            SerEvent::SkipField("image_tokens"),
            SerEvent::SkipField("cache_write_tokens"),
            SerEvent::EndStruct,
            SerEvent::EndStruct,
            SerEvent::EndStruct,
        ]
    );

    let empty = EmbeddingResponse {
        object: "list".to_string(),
        data: vec![],
        model: "m".to_string(),
        usage: UsageInfo {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            reasoning_tokens: None,
            prompt_tokens_details: None,
        },
    };
    assert_eq!(
        serde_json::to_string(&empty).expect("empty embedding response serializes"),
        r#"{"object":"list","data":[],"model":"m","usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}"#
    );
    let empty_floats = EmbeddingObject {
        object: "embedding".to_string(),
        embedding: Embedding::Floats(vec![]),
        index: u32::MAX,
    };
    assert_eq!(
        serde_json::to_string(&empty_floats).expect("empty float embedding object serializes"),
        format!(
            r#"{{"object":"embedding","embedding":[],"index":{}}}"#,
            u32::MAX
        )
    );
    assert_eq!(
        EventRecorder::record(&empty_floats),
        vec![
            SerEvent::StartStruct("EmbeddingObject", 3),
            SerEvent::Field("object"),
            SerEvent::Str("embedding".to_string()),
            SerEvent::Field("embedding"),
            SerEvent::StartSeq(Some(0)),
            SerEvent::EndSeq,
            SerEvent::Field("index"),
            SerEvent::U32(u32::MAX),
            SerEvent::EndStruct,
        ]
    );
}

#[test]
fn classify_response_direct_serialize_matches_wire_layout_and_serde_events() {
    let batch = ClassifyResponse::new(
        "classify-\"1\"".to_string(),
        "cls-model".to_string(),
        1_700_000_000,
        vec![
            ClassifyData {
                index: 0,
                label: "POSITIVE".to_string(),
                probs: vec![0.25, 0.75],
                num_classes: 2,
            },
            ClassifyData {
                index: 1,
                label: "NEG\n".to_string(),
                probs: vec![],
                num_classes: 0,
            },
        ],
        UsageInfo {
            prompt_tokens: 5,
            completion_tokens: 0,
            total_tokens: 5,
            reasoning_tokens: None,
            prompt_tokens_details: None,
        },
    );

    let expected_json = r#"{"id":"classify-\"1\"","object":"list","created":1700000000,"model":"cls-model","data":[{"index":0,"label":"POSITIVE","probs":[0.25,0.75],"num_classes":2},{"index":1,"label":"NEG\n","probs":[],"num_classes":0}],"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5}}"#;
    let compact = serde_json::to_string(&batch).expect("classify response serializes to string");
    assert_eq!(compact, expected_json);
    assert_eq!(
        serde_json::to_vec(&batch).expect("classify response serializes to vec"),
        expected_json.as_bytes()
    );
    let expected_value: Value =
        serde_json::from_str(expected_json).expect("expected classify JSON parses");
    assert_eq!(
        serde_json::to_value(&batch).expect("classify response serializes to value"),
        expected_value
    );
    let pretty = serde_json::to_string_pretty(&batch).expect("classify response serializes pretty");
    assert_eq!(
        serde_json::from_str::<Value>(&pretty).expect("pretty classify JSON parses"),
        expected_value
    );
    let roundtrip: ClassifyResponse =
        serde_json::from_str(&compact).expect("classify response round-trips");
    assert_eq!(
        serde_json::to_string(&roundtrip).expect("round-tripped classify serializes"),
        expected_json
    );

    let events = EventRecorder::record(&batch);
    assert_eq!(
        events,
        vec![
            SerEvent::StartStruct("ClassifyResponse", 6),
            SerEvent::Field("id"),
            SerEvent::Str("classify-\"1\"".to_string()),
            SerEvent::Field("object"),
            SerEvent::Str("list".to_string()),
            SerEvent::Field("created"),
            SerEvent::U64(1_700_000_000),
            SerEvent::Field("model"),
            SerEvent::Str("cls-model".to_string()),
            SerEvent::Field("data"),
            SerEvent::StartSeq(Some(2)),
            SerEvent::StartStruct("ClassifyData", 4),
            SerEvent::Field("index"),
            SerEvent::U32(0),
            SerEvent::Field("label"),
            SerEvent::Str("POSITIVE".to_string()),
            SerEvent::Field("probs"),
            SerEvent::StartSeq(Some(2)),
            SerEvent::F32(0.25_f32.to_bits()),
            SerEvent::F32(0.75_f32.to_bits()),
            SerEvent::EndSeq,
            SerEvent::Field("num_classes"),
            SerEvent::U32(2),
            SerEvent::EndStruct,
            SerEvent::StartStruct("ClassifyData", 4),
            SerEvent::Field("index"),
            SerEvent::U32(1),
            SerEvent::Field("label"),
            SerEvent::Str("NEG\n".to_string()),
            SerEvent::Field("probs"),
            SerEvent::StartSeq(Some(0)),
            SerEvent::EndSeq,
            SerEvent::Field("num_classes"),
            SerEvent::U32(0),
            SerEvent::EndStruct,
            SerEvent::EndSeq,
            SerEvent::Field("usage"),
            SerEvent::StartStruct("UsageInfo", 3),
            SerEvent::Field("prompt_tokens"),
            SerEvent::U32(5),
            SerEvent::Field("completion_tokens"),
            SerEvent::U32(0),
            SerEvent::Field("total_tokens"),
            SerEvent::U32(5),
            SerEvent::SkipField("reasoning_tokens"),
            SerEvent::SkipField("prompt_tokens_details"),
            SerEvent::EndStruct,
            SerEvent::EndStruct,
        ]
    );

    let boundary = ClassifyResponse::new(
        String::new(),
        String::new(),
        u64::MAX,
        vec![],
        UsageInfo {
            prompt_tokens: u32::MAX,
            completion_tokens: 0,
            total_tokens: u32::MAX,
            reasoning_tokens: None,
            prompt_tokens_details: None,
        },
    );
    assert_eq!(
        serde_json::to_string(&boundary).expect("boundary classify response serializes"),
        format!(
            r#"{{"id":"","object":"list","created":{},"model":"","data":[],"usage":{{"prompt_tokens":{},"completion_tokens":0,"total_tokens":{}}}}}"#,
            u64::MAX,
            u32::MAX,
            u32::MAX
        )
    );
}

#[test]
fn classify_request_custom_deserialize_and_validate_cover_all_fields_and_errors() {
    let full = r#"{
        "z_ext": true,
        "a_ext": 7,
        "z_ext": false,
        "priority": -3,
        "rid": "r-9",
        "user": "u-9",
        "input": ["good", "bad"],
        "model": "cls-m"
    }"#;
    let req: ClassifyRequest = serde_json::from_str(full).expect("full classify request parses");
    assert_eq!(req.model, "cls-m");
    assert_eq!(req.input, json!(["good", "bad"]));
    assert_eq!(req.user.as_deref(), Some("u-9"));
    assert_eq!(req.rid.as_deref(), Some("r-9"));
    assert_eq!(req.priority, Some(-3));
    let keys: Vec<&str> = req.other.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["z_ext", "a_ext"]);
    assert_eq!(req.other["z_ext"], json!(false));
    assert_eq!(req.other["a_ext"], json!(7));
    assert!(req.validate().is_ok());
    assert!(req.validate_with_args(()).is_ok());

    let from_val: ClassifyRequest =
        serde_json::from_value(serde_json::from_str::<Value>(full).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_string(&from_val).unwrap(),
        serde_json::to_string(&req).unwrap()
    );

    let bad: ClassifyRequest =
        serde_json::from_str(r#"{"model":"m","input":[{"text":"a"}]}"#).unwrap();
    let errs = bad
        .validate()
        .expect_err("object array refused on classify");
    let errs_args = bad
        .validate_with_args(())
        .expect_err("validate_with_args matches validate");
    assert_eq!(errs.field_errors(), errs_args.field_errors());
    assert_eq!(
        errs.field_errors()["input"][0].code.as_ref(),
        "invalid_type"
    );
    assert_eq!(
        errs.field_errors()["input"][0].params["value"],
        json!([{"text": "a"}])
    );

    for (body, expected) in [
        ("{}", "missing field `model`"),
        (r#"{"model":"m"}"#, "missing field `input`"),
        (r#"{"priority":1,"model":"m"}"#, "missing field `input`"),
        (r#"["m","hi"]"#, "expected struct ClassifyRequest"),
        (
            r#"{"model":"m","priority":1,"model":"m2","input":"hi"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","input":"a","priority":1,"input":"b"}"#,
            "duplicate field `input`",
        ),
        (
            r#"{"model":"m","input":"hi","user":null,"user":"u"}"#,
            "duplicate field `user`",
        ),
        (
            r#"{"model":"m","input":"hi","rid":null,"rid":"r"}"#,
            "duplicate field `rid`",
        ),
        (
            r#"{"model":"m","input":"hi","priority":null,"priority":2}"#,
            "duplicate field `priority`",
        ),
    ] {
        let err = serde_json::from_str::<ClassifyRequest>(body)
            .expect_err(body)
            .to_string();
        assert!(err.contains(expected), "{body}: {err}");
    }
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn embedding_and_classify_validated_json_preserve_error_envelopes() {
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use openai_protocol::validated::ValidatedJson;

    async fn extract_err<T>(body: &'static str) -> (StatusCode, Value)
    where
        T: serde::de::DeserializeOwned
            + Validate
            + openai_protocol::validated::Normalizable
            + Send
            + 'static,
    {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = ValidatedJson::<T>::from_request(req, &())
            .await
            .err()
            .expect("request should be refused");
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    let (status, err) =
        extract_err::<EmbeddingRequest>(r#"{"model":"m","input":"hi","dimensions":0}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "dimensions");
    assert_eq!(err["error"]["code"], "integer_below_min_value");

    let (status, err) =
        extract_err::<EmbeddingRequest>(r#"{"model":"m","input":"hi","dimensions":"bad"}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "dimensions");
    assert_eq!(err["error"]["code"], "invalid_type");

    let (status, err) = extract_err::<ClassifyRequest>(r#"{"model":"m","input":""}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "input");
    assert_eq!(err["error"]["code"], "empty_input");

    let (status, err) =
        extract_err::<ClassifyRequest>(r#"{"model":"m","input":"hi","priority":"bad"}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "priority");
    assert_eq!(err["error"]["code"], "invalid_type");
}
