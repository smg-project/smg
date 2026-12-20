use openai_protocol::common::{CompletionTokensDetails, PromptTokenUsageInfo, Usage, UsageInfo};
use serde::{ser, Serialize};

fn expected_object(entries: &[(&str, String)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(k);
        out.push_str("\":");
        out.push_str(v);
    }
    out.push('}');
    out
}

fn assert_wire_and_value_parity<T: Serialize>(
    value: &T,
    expected_json: &str,
) -> serde_json::Result<()> {
    let s = serde_json::to_string(value)?;
    assert_eq!(s, expected_json);
    assert_eq!(serde_json::to_vec(value)?, s.as_bytes());
    let val = serde_json::to_value(value)?;
    assert_eq!(serde_json::to_string(&val)?, s);
    let pretty = serde_json::to_string_pretty(value)?;
    let expected_pretty = serde_json::to_string_pretty(&val)?;
    assert_eq!(pretty, expected_pretty);
    Ok(())
}

#[derive(Debug)]
struct LenCheckError(String);

impl std::fmt::Display for LenCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LenCheckError {}

impl ser::Error for LenCheckError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

fn unexpected_type<T>() -> Result<T, LenCheckError> {
    Err(LenCheckError("unexpected serialized type".to_string()))
}

struct ExactLenSerializer;

struct ExactLenStruct {
    expected: usize,
    actual: usize,
}

impl ser::SerializeStruct for ExactLenStruct {
    type Ok = ();
    type Error = LenCheckError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        _key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.actual += 1;
        value.serialize(ExactLenSerializer)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        assert_eq!(self.actual, self.expected, "SerializeStruct len mismatch");
        Ok(())
    }
}

impl ser::Serializer for ExactLenSerializer {
    type Ok = ();
    type Error = LenCheckError;
    type SerializeSeq = ser::Impossible<(), LenCheckError>;
    type SerializeTuple = ser::Impossible<(), LenCheckError>;
    type SerializeTupleStruct = ser::Impossible<(), LenCheckError>;
    type SerializeTupleVariant = ser::Impossible<(), LenCheckError>;
    type SerializeMap = ser::Impossible<(), LenCheckError>;
    type SerializeStruct = ExactLenStruct;
    type SerializeStructVariant = ser::Impossible<(), LenCheckError>;

    fn serialize_u32(self, _v: u32) -> Result<(), Self::Error> {
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), Self::Error> {
        v.serialize(self)
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(ExactLenStruct {
            expected: len,
            actual: 0,
        })
    }

    fn serialize_bool(self, _v: bool) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_i8(self, _v: i8) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_i16(self, _v: i16) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_i32(self, _v: i32) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_i64(self, _v: i64) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_u8(self, _v: u8) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_u16(self, _v: u16) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_u64(self, _v: u64) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_f32(self, _v: f32) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_f64(self, _v: f64) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_char(self, _v: char) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_str(self, _v: &str) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_unit(self) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
    ) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        unexpected_type()
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        unexpected_type()
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        unexpected_type()
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        unexpected_type()
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        unexpected_type()
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        unexpected_type()
    }
}

#[test]
fn usage_and_token_details_direct_serialize_matches_exact_field_order_and_skip_none() {
    for mask in 0u8..32 {
        let details = CompletionTokensDetails {
            reasoning_tokens: (mask & 1 != 0).then_some(1),
            audio_tokens: (mask & 2 != 0).then_some(2),
            accepted_prediction_tokens: (mask & 4 != 0).then_some(3),
            rejected_prediction_tokens: (mask & 8 != 0).then_some(u32::MAX),
            text_tokens: (mask & 16 != 0).then_some(5),
        };
        let mut entries = Vec::new();
        if let Some(v) = details.reasoning_tokens {
            entries.push(("reasoning_tokens", v.to_string()));
        }
        if let Some(v) = details.audio_tokens {
            entries.push(("audio_tokens", v.to_string()));
        }
        if let Some(v) = details.accepted_prediction_tokens {
            entries.push(("accepted_prediction_tokens", v.to_string()));
        }
        if let Some(v) = details.rejected_prediction_tokens {
            entries.push(("rejected_prediction_tokens", v.to_string()));
        }
        if let Some(v) = details.text_tokens {
            entries.push(("text_tokens", v.to_string()));
        }
        assert_wire_and_value_parity(&details, &expected_object(&entries)).unwrap();
        details.serialize(ExactLenSerializer).unwrap();
    }

    for mask in 0u8..16 {
        let info = PromptTokenUsageInfo {
            cached_tokens: if mask == 0 { 0 } else { 7 },
            audio_tokens: (mask & 1 != 0).then_some(11),
            text_tokens: (mask & 2 != 0).then_some(22),
            image_tokens: (mask & 4 != 0).then_some(33),
            cache_write_tokens: (mask & 8 != 0).then_some(u32::MAX),
        };
        let mut entries = vec![("cached_tokens", info.cached_tokens.to_string())];
        if let Some(v) = info.audio_tokens {
            entries.push(("audio_tokens", v.to_string()));
        }
        if let Some(v) = info.text_tokens {
            entries.push(("text_tokens", v.to_string()));
        }
        if let Some(v) = info.image_tokens {
            entries.push(("image_tokens", v.to_string()));
        }
        if let Some(v) = info.cache_write_tokens {
            entries.push(("cache_write_tokens", v.to_string()));
        }
        assert_wire_and_value_parity(&info, &expected_object(&entries)).unwrap();
        info.serialize(ExactLenSerializer).unwrap();
    }

    for mask in 0u8..4 {
        let ptd = (mask & 2 != 0).then_some(PromptTokenUsageInfo {
            cached_tokens: 4,
            audio_tokens: Some(0),
            text_tokens: Some(9),
            image_tokens: None,
            cache_write_tokens: Some(12),
        });
        let info = UsageInfo {
            prompt_tokens: 16,
            completion_tokens: 8,
            total_tokens: 24,
            reasoning_tokens: (mask & 1 != 0).then_some(5),
            prompt_tokens_details: ptd,
        };
        let mut entries = vec![
            ("prompt_tokens", "16".to_string()),
            ("completion_tokens", "8".to_string()),
            ("total_tokens", "24".to_string()),
        ];
        if let Some(v) = info.reasoning_tokens {
            entries.push(("reasoning_tokens", v.to_string()));
        }
        if let Some(ref d) = info.prompt_tokens_details {
            entries.push(("prompt_tokens_details", serde_json::to_string(d).unwrap()));
        }
        assert_wire_and_value_parity(&info, &expected_object(&entries)).unwrap();
        info.serialize(ExactLenSerializer).unwrap();
    }

    let complete = Usage::from_counts(18, 9).with_complete_details();
    assert_wire_and_value_parity(
        &complete,
        r#"{"prompt_tokens":18,"completion_tokens":9,"total_tokens":27,"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":0,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}}"#,
    )
    .unwrap();
    complete.serialize(ExactLenSerializer).unwrap();

    let bare = Usage::from_counts(5, 6);
    assert_wire_and_value_parity(
        &bare,
        r#"{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}"#,
    )
    .unwrap();
    bare.serialize(ExactLenSerializer).unwrap();

    let full = Usage {
        prompt_tokens: 64,
        completion_tokens: 24,
        total_tokens: 88,
        prompt_tokens_details: Some(PromptTokenUsageInfo {
            cached_tokens: 10,
            audio_tokens: Some(1),
            text_tokens: Some(2),
            image_tokens: Some(3),
            cache_write_tokens: Some(4),
        }),
        completion_tokens_details: Some(CompletionTokensDetails {
            reasoning_tokens: Some(8),
            audio_tokens: Some(0),
            accepted_prediction_tokens: Some(3),
            rejected_prediction_tokens: Some(2),
            text_tokens: Some(11),
        }),
    };
    assert_wire_and_value_parity(
        &full,
        r#"{"prompt_tokens":64,"completion_tokens":24,"total_tokens":88,"prompt_tokens_details":{"cached_tokens":10,"audio_tokens":1,"text_tokens":2,"image_tokens":3,"cache_write_tokens":4},"completion_tokens_details":{"reasoning_tokens":8,"audio_tokens":0,"accepted_prediction_tokens":3,"rejected_prediction_tokens":2,"text_tokens":11}}"#,
    )
    .unwrap();
    full.serialize(ExactLenSerializer).unwrap();
}
