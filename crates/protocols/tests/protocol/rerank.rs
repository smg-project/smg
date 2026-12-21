use std::collections::HashMap;

use openai_protocol::{
    common::{StringOrArray, UsageInfo},
    rerank::{RerankResponse, RerankResult},
};
use serde::{
    ser::{Impossible, SerializeMap, SerializeSeq, SerializeStruct},
    Serialize, Serializer,
};
use serde_json::{json, Value};

#[derive(Debug, PartialEq)]
enum SerEvent {
    Bool(bool),
    I64(i64),
    U32(u32),
    U64(u64),
    F32(u32),
    F64(u64),
    Str(String),
    None,
    Some,
    StartSeq(Option<usize>),
    EndSeq,
    StartMap(Option<usize>),
    MapKey,
    MapVal,
    EndMap,
    StartStruct(&'static str, usize),
    Field(&'static str),
    SkipField(&'static str),
    EndStruct,
}

#[derive(Debug, PartialEq)]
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
    fn record<T: Serialize>(value: &T) -> Result<Vec<SerEvent>, RecordError> {
        let mut recorder = Self(Vec::new());
        value.serialize(&mut recorder)?;
        Ok(recorder.0)
    }
}

impl<'a> Serializer for &'a mut EventRecorder {
    type Ok = ();
    type Error = RecordError;
    type SerializeSeq = &'a mut EventRecorder;
    type SerializeTuple = Impossible<(), RecordError>;
    type SerializeTupleStruct = Impossible<(), RecordError>;
    type SerializeTupleVariant = Impossible<(), RecordError>;
    type SerializeMap = &'a mut EventRecorder;
    type SerializeStruct = &'a mut EventRecorder;
    type SerializeStructVariant = Impossible<(), RecordError>;

    fn serialize_bool(self, v: bool) -> Result<(), RecordError> {
        self.0.push(SerEvent::Bool(v));
        Ok(())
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
    fn serialize_i64(self, v: i64) -> Result<(), RecordError> {
        self.0.push(SerEvent::I64(v));
        Ok(())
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
    fn serialize_f64(self, v: f64) -> Result<(), RecordError> {
        self.0.push(SerEvent::F64(v.to_bits()));
        Ok(())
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
    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, RecordError> {
        self.0.push(SerEvent::StartMap(len));
        Ok(self)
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

impl SerializeMap for &mut EventRecorder {
    type Ok = ();
    type Error = RecordError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), RecordError> {
        self.0.push(SerEvent::MapKey);
        key.serialize(&mut **self)
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), RecordError> {
        self.0.push(SerEvent::MapVal);
        value.serialize(&mut **self)
    }

    fn end(self) -> Result<(), RecordError> {
        self.0.push(SerEvent::EndMap);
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

fn four_mask_response() -> RerankResponse {
    RerankResponse {
        results: vec![
            RerankResult {
                score: 0.875,
                document: None,
                index: 0,
                meta_info: None,
            },
            RerankResult {
                score: 0.75,
                document: Some("Paris".into()),
                index: 1,
                meta_info: None,
            },
            RerankResult {
                score: 0.5,
                document: None,
                index: 2,
                meta_info: Some(HashMap::from([("src".into(), json!("wiki"))])),
            },
            RerankResult {
                score: 0.25,
                document: Some("Berlin".into()),
                index: 3,
                meta_info: Some(HashMap::new()),
            },
        ],
        model: "rerank-m".into(),
        usage: Some(UsageInfo {
            prompt_tokens: 24,
            completion_tokens: 0,
            total_tokens: 24,
            reasoning_tokens: None,
            prompt_tokens_details: None,
        }),
        object: "rerank".into(),
        id: Some(StringOrArray::String("rerank-1".into())),
        created: 1_700_000_000,
    }
}

#[test]
fn rerank_response_direct_serialize_preserves_serde_data_model_events() {
    use SerEvent::{
        EndMap, EndSeq, EndStruct, Field, MapKey, MapVal, None as EvNone, SkipField,
        Some as EvSome, StartMap, StartSeq, StartStruct, Str, F32, I64, U32, U64,
    };

    let response = four_mask_response();
    let expected = vec![
        StartStruct("RerankResponse", 6),
        Field("results"),
        StartSeq(Some(4)),
        StartStruct("RerankResult", 2),
        Field("score"),
        F32(0.875_f32.to_bits()),
        SkipField("document"),
        Field("index"),
        U64(0),
        SkipField("meta_info"),
        EndStruct,
        StartStruct("RerankResult", 3),
        Field("score"),
        F32(0.75_f32.to_bits()),
        Field("document"),
        EvSome,
        Str("Paris".into()),
        Field("index"),
        U64(1),
        SkipField("meta_info"),
        EndStruct,
        StartStruct("RerankResult", 3),
        Field("score"),
        F32(0.5_f32.to_bits()),
        SkipField("document"),
        Field("index"),
        U64(2),
        Field("meta_info"),
        EvSome,
        StartMap(Some(1)),
        MapKey,
        Str("src".into()),
        MapVal,
        Str("wiki".into()),
        EndMap,
        EndStruct,
        StartStruct("RerankResult", 4),
        Field("score"),
        F32(0.25_f32.to_bits()),
        Field("document"),
        EvSome,
        Str("Berlin".into()),
        Field("index"),
        U64(3),
        Field("meta_info"),
        EvSome,
        StartMap(Some(0)),
        EndMap,
        EndStruct,
        EndSeq,
        Field("model"),
        Str("rerank-m".into()),
        Field("usage"),
        EvSome,
        StartStruct("UsageInfo", 3),
        Field("prompt_tokens"),
        U32(24),
        Field("completion_tokens"),
        U32(0),
        Field("total_tokens"),
        U32(24),
        SkipField("reasoning_tokens"),
        SkipField("prompt_tokens_details"),
        EndStruct,
        Field("object"),
        Str("rerank".into()),
        Field("id"),
        EvSome,
        Str("rerank-1".into()),
        Field("created"),
        I64(1_700_000_000),
        EndStruct,
    ];
    assert_eq!(EventRecorder::record(&response), Ok(expected));

    let minimal = RerankResponse {
        results: vec![],
        model: "m".into(),
        usage: None,
        object: "rerank".into(),
        id: None,
        created: -1,
    };
    let expected_minimal = vec![
        StartStruct("RerankResponse", 6),
        Field("results"),
        StartSeq(Some(0)),
        EndSeq,
        Field("model"),
        Str("m".into()),
        Field("usage"),
        EvNone,
        Field("object"),
        Str("rerank".into()),
        Field("id"),
        EvNone,
        Field("created"),
        I64(-1),
        EndStruct,
    ];
    assert_eq!(EventRecorder::record(&minimal), Ok(expected_minimal));

    let array_id = RerankResponse {
        id: Some(StringOrArray::Array(vec!["id-1".into(), "id-2".into()])),
        ..minimal
    };
    let expected_array_id = vec![
        StartStruct("RerankResponse", 6),
        Field("results"),
        StartSeq(Some(0)),
        EndSeq,
        Field("model"),
        Str("m".into()),
        Field("usage"),
        EvNone,
        Field("object"),
        Str("rerank".into()),
        Field("id"),
        EvSome,
        StartSeq(Some(2)),
        Str("id-1".into()),
        Str("id-2".into()),
        EndSeq,
        Field("created"),
        I64(-1),
        EndStruct,
    ];
    assert_eq!(EventRecorder::record(&array_id), Ok(expected_array_id));
}

#[test]
fn rerank_response_direct_serialize_matches_exact_json_and_roundtrips() {
    let response = four_mask_response();
    let expected_json = concat!(
        r#"{"results":["#,
        r#"{"score":0.875,"index":0},"#,
        r#"{"score":0.75,"document":"Paris","index":1},"#,
        r#"{"score":0.5,"index":2,"meta_info":{"src":"wiki"}},"#,
        r#"{"score":0.25,"document":"Berlin","index":3,"meta_info":{}}"#,
        r#"],"model":"rerank-m","usage":{"prompt_tokens":24,"completion_tokens":0,"total_tokens":24},"object":"rerank","id":"rerank-1","created":1700000000}"#
    );

    let wire = serde_json::to_string(&response).expect("to_string");
    assert_eq!(wire, expected_json);
    assert_eq!(
        serde_json::to_vec(&response).expect("to_vec"),
        wire.as_bytes()
    );
    let expected_val: Value = serde_json::from_str(expected_json).expect("expected json");
    assert_eq!(
        serde_json::to_value(&response).expect("to_value"),
        expected_val
    );
    let pretty = serde_json::to_string_pretty(&response).expect("pretty");
    assert_eq!(
        serde_json::from_str::<Value>(&pretty).expect("parse pretty"),
        expected_val
    );

    let roundtripped: RerankResponse = serde_json::from_str(&wire).expect("roundtrip");
    assert_eq!(
        serde_json::to_string(&roundtripped).expect("re-serialize"),
        expected_json
    );
    assert_eq!(
        EventRecorder::record(&roundtripped),
        EventRecorder::record(&response)
    );

    let empty_with_array_id = RerankResponse {
        results: vec![],
        model: "m".into(),
        usage: None,
        object: "rerank".into(),
        id: Some(StringOrArray::Array(vec!["a".into(), "b".into()])),
        created: 0,
    };
    let expected_array_json =
        r#"{"results":[],"model":"m","usage":null,"object":"rerank","id":["a","b"],"created":0}"#;
    let array_wire = serde_json::to_string(&empty_with_array_id).expect("array to_string");
    assert_eq!(array_wire, expected_array_json);
    let array_back: RerankResponse = serde_json::from_str(&array_wire).expect("array roundtrip");
    assert_eq!(
        serde_json::to_string(&array_back).expect("array re-serialize"),
        expected_array_json
    );
}
