use std::sync::Arc;

use openai_protocol::generate::{
    GenerateFinishReason, GenerateFinishType, GenerateMetaInfo, GenerateResponse,
};
use serde::{de, ser, Deserialize, Serialize};
use serde_json::{json, Value};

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

fn assert_wire_and_value_parity<T: Serialize + de::DeserializeOwned>(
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
    let back: T = serde_json::from_str(&s)?;
    assert_eq!(serde_json::to_string(&back)?, s);
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum SerEvent {
    StructStart(&'static str, usize),
    Field(&'static str),
    SkipField(&'static str),
    StructEnd,
    SeqStart(Option<usize>),
    SeqEnd,
    MapStart(Option<usize>),
    MapEnd,
    Some,
    None,
    UnitVariant(&'static str, u32, &'static str),
    Bool(bool),
    I64(i64),
    U32(u32),
    U64(u64),
    F64Bits(u64),
    Str(String),
    Unit,
}

#[derive(Debug)]
struct EventError(String);

impl std::fmt::Display for EventError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EventError {}

impl ser::Error for EventError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl de::Error for EventError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

fn unexpected_type<T>() -> Result<T, EventError> {
    Err(EventError("unexpected serialized type".to_string()))
}

struct RecordingSerializer<'a> {
    events: &'a mut Vec<SerEvent>,
}

struct RecordingSeq<'a> {
    events: &'a mut Vec<SerEvent>,
    expected: Option<usize>,
    actual: usize,
}

struct RecordingMap<'a> {
    events: &'a mut Vec<SerEvent>,
    expected: Option<usize>,
    actual: usize,
}

struct RecordingStruct<'a> {
    events: &'a mut Vec<SerEvent>,
    expected: usize,
    actual: usize,
}

impl ser::SerializeSeq for RecordingSeq<'_> {
    type Ok = ();
    type Error = EventError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.actual += 1;
        value.serialize(RecordingSerializer {
            events: self.events,
        })
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        if let Some(expected) = self.expected {
            assert_eq!(self.actual, expected, "SerializeSeq len mismatch");
        }
        self.events.push(SerEvent::SeqEnd);
        Ok(())
    }
}

impl ser::SerializeMap for RecordingMap<'_> {
    type Ok = ();
    type Error = EventError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        self.actual += 1;
        key.serialize(RecordingSerializer {
            events: self.events,
        })
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(RecordingSerializer {
            events: self.events,
        })
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        if let Some(expected) = self.expected {
            assert_eq!(self.actual, expected, "SerializeMap len mismatch");
        }
        self.events.push(SerEvent::MapEnd);
        Ok(())
    }
}

impl ser::SerializeStruct for RecordingStruct<'_> {
    type Ok = ();
    type Error = EventError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.actual += 1;
        self.events.push(SerEvent::Field(key));
        value.serialize(RecordingSerializer {
            events: self.events,
        })
    }

    fn skip_field(&mut self, key: &'static str) -> Result<(), Self::Error> {
        self.events.push(SerEvent::SkipField(key));
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        assert_eq!(self.actual, self.expected, "SerializeStruct len mismatch");
        self.events.push(SerEvent::StructEnd);
        Ok(())
    }
}

impl<'a> ser::Serializer for RecordingSerializer<'a> {
    type Ok = ();
    type Error = EventError;
    type SerializeSeq = RecordingSeq<'a>;
    type SerializeTuple = ser::Impossible<(), EventError>;
    type SerializeTupleStruct = ser::Impossible<(), EventError>;
    type SerializeTupleVariant = ser::Impossible<(), EventError>;
    type SerializeMap = RecordingMap<'a>;
    type SerializeStruct = RecordingStruct<'a>;
    type SerializeStructVariant = ser::Impossible<(), EventError>;

    fn serialize_bool(self, v: bool) -> Result<(), Self::Error> {
        self.events.push(SerEvent::Bool(v));
        Ok(())
    }

    fn serialize_i64(self, v: i64) -> Result<(), Self::Error> {
        self.events.push(SerEvent::I64(v));
        Ok(())
    }

    fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
        self.events.push(SerEvent::U32(v));
        Ok(())
    }

    fn serialize_u64(self, v: u64) -> Result<(), Self::Error> {
        self.events.push(SerEvent::U64(v));
        Ok(())
    }

    fn serialize_f64(self, v: f64) -> Result<(), Self::Error> {
        self.events.push(SerEvent::F64Bits(v.to_bits()));
        Ok(())
    }

    fn serialize_str(self, v: &str) -> Result<(), Self::Error> {
        self.events.push(SerEvent::Str(v.to_string()));
        Ok(())
    }

    fn serialize_none(self) -> Result<(), Self::Error> {
        self.events.push(SerEvent::None);
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), Self::Error> {
        self.events.push(SerEvent::Some);
        v.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), Self::Error> {
        self.events.push(SerEvent::Unit);
        Ok(())
    }

    fn serialize_unit_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
    ) -> Result<(), Self::Error> {
        self.events
            .push(SerEvent::UnitVariant(name, variant_index, variant));
        Ok(())
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        self.events.push(SerEvent::SeqStart(len));
        Ok(RecordingSeq {
            events: self.events,
            expected: len,
            actual: 0,
        })
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        self.events.push(SerEvent::MapStart(len));
        Ok(RecordingMap {
            events: self.events,
            expected: len,
            actual: 0,
        })
    }

    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.events.push(SerEvent::StructStart(name, len));
        Ok(RecordingStruct {
            events: self.events,
            expected: len,
            actual: 0,
        })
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
    fn serialize_u8(self, _v: u8) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_u16(self, _v: u16) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_f32(self, _v: f32) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_char(self, _v: char) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
        unexpected_type()
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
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

fn record_events<T: Serialize>(value: &T) -> Result<Vec<SerEvent>, EventError> {
    let mut events = Vec::new();
    value.serialize(RecordingSerializer {
        events: &mut events,
    })?;
    Ok(events)
}

fn push_finish_type_events(events: &mut Vec<SerEvent>, finish_type: &GenerateFinishType) {
    match finish_type {
        GenerateFinishType::Length => {
            events.push(SerEvent::UnitVariant("GenerateFinishType", 0, "length"));
        }
        GenerateFinishType::Stop => {
            events.push(SerEvent::UnitVariant("GenerateFinishType", 1, "stop"));
        }
    }
}

fn push_value_events(events: &mut Vec<SerEvent>, value: &Value) -> Result<(), EventError> {
    value.serialize(RecordingSerializer { events })
}

fn push_finish_reason_events(
    events: &mut Vec<SerEvent>,
    reason: &GenerateFinishReason,
) -> Result<(), EventError> {
    match reason {
        GenerateFinishReason::Length {
            finish_type,
            length,
        } => {
            events.push(SerEvent::StructStart("GenerateFinishReason", 2));
            events.push(SerEvent::Field("type"));
            push_finish_type_events(events, finish_type);
            events.push(SerEvent::Field("length"));
            events.push(SerEvent::U32(*length));
            events.push(SerEvent::StructEnd);
        }
        GenerateFinishReason::Stop { finish_type } => {
            events.push(SerEvent::StructStart("GenerateFinishReason", 1));
            events.push(SerEvent::Field("type"));
            push_finish_type_events(events, finish_type);
            events.push(SerEvent::StructEnd);
        }
        GenerateFinishReason::Other(value) => push_value_events(events, value)?,
    }
    Ok(())
}

fn push_logprobs_events(events: &mut Vec<SerEvent>, rows: &[Vec<Option<f64>>]) {
    events.push(SerEvent::SeqStart(Some(rows.len())));
    for row in rows {
        events.push(SerEvent::SeqStart(Some(row.len())));
        for item in row {
            if let Some(v) = item {
                events.push(SerEvent::Some);
                events.push(SerEvent::F64Bits(v.to_bits()));
            } else {
                events.push(SerEvent::None);
            }
        }
        events.push(SerEvent::SeqEnd);
    }
    events.push(SerEvent::SeqEnd);
}

fn push_u32_slice_events(events: &mut Vec<SerEvent>, ids: &[u32]) {
    events.push(SerEvent::SeqStart(Some(ids.len())));
    for &id in ids {
        events.push(SerEvent::U32(id));
    }
    events.push(SerEvent::SeqEnd);
}

fn expected_meta_events(meta: &GenerateMetaInfo) -> Result<Vec<SerEvent>, EventError> {
    let len = 7
        + usize::from(meta.input_token_logprobs.is_some())
        + usize::from(meta.output_token_logprobs.is_some())
        + usize::from(meta.reasoning_tokens.is_some())
        + usize::from(meta.matched_stop.is_some());
    let mut events = vec![
        SerEvent::StructStart("GenerateMetaInfo", len),
        SerEvent::Field("id"),
        SerEvent::Str(meta.id.clone()),
        SerEvent::Field("finish_reason"),
    ];
    push_finish_reason_events(&mut events, &meta.finish_reason)?;
    events.push(SerEvent::Field("prompt_tokens"));
    events.push(SerEvent::U32(meta.prompt_tokens));
    events.push(SerEvent::Field("weight_version"));
    events.push(SerEvent::Str(meta.weight_version.clone()));
    if let Some(ref lp) = meta.input_token_logprobs {
        events.push(SerEvent::Field("input_token_logprobs"));
        events.push(SerEvent::Some);
        push_logprobs_events(&mut events, lp);
    } else {
        events.push(SerEvent::SkipField("input_token_logprobs"));
    }
    events.push(SerEvent::SkipField("input_token_ids_logprobs"));
    if let Some(ref lp) = meta.output_token_logprobs {
        events.push(SerEvent::Field("output_token_logprobs"));
        events.push(SerEvent::Some);
        push_logprobs_events(&mut events, lp);
    } else {
        events.push(SerEvent::SkipField("output_token_logprobs"));
    }
    events.push(SerEvent::Field("completion_tokens"));
    events.push(SerEvent::U32(meta.completion_tokens));
    events.push(SerEvent::Field("cached_tokens"));
    events.push(SerEvent::U32(meta.cached_tokens));
    if let Some(v) = meta.reasoning_tokens {
        events.push(SerEvent::Field("reasoning_tokens"));
        events.push(SerEvent::Some);
        events.push(SerEvent::U32(v));
    } else {
        events.push(SerEvent::SkipField("reasoning_tokens"));
    }
    events.push(SerEvent::Field("e2e_latency"));
    events.push(SerEvent::F64Bits(meta.e2e_latency.to_bits()));
    if let Some(ref stop) = meta.matched_stop {
        events.push(SerEvent::Field("matched_stop"));
        events.push(SerEvent::Some);
        push_value_events(&mut events, stop)?;
    } else {
        events.push(SerEvent::SkipField("matched_stop"));
    }
    events.push(SerEvent::StructEnd);
    Ok(events)
}

fn expected_response_events(resp: &GenerateResponse) -> Result<Vec<SerEvent>, EventError> {
    let len = 3 + usize::from(resp.prompt_token_ids.is_some());
    let mut events = vec![
        SerEvent::StructStart("GenerateResponse", len),
        SerEvent::Field("text"),
        SerEvent::Str(resp.text.clone()),
        SerEvent::Field("output_ids"),
    ];
    push_u32_slice_events(&mut events, &resp.output_ids);
    if let Some(ref ids) = resp.prompt_token_ids {
        events.push(SerEvent::Field("prompt_token_ids"));
        events.push(SerEvent::Some);
        push_u32_slice_events(&mut events, ids);
    } else {
        events.push(SerEvent::SkipField("prompt_token_ids"));
    }
    events.push(SerEvent::Field("meta_info"));
    events.extend(expected_meta_events(&resp.meta_info)?);
    events.push(SerEvent::StructEnd);
    Ok(events)
}

struct TaggedEventDeserializer<'a> {
    events: &'a [SerEvent],
}

impl TaggedEventDeserializer<'_> {
    fn next_event(&mut self) -> Result<&SerEvent, EventError> {
        let (first, rest) = self
            .events
            .split_first()
            .ok_or_else(|| EventError("unexpected end of event stream".to_string()))?;
        self.events = rest;
        Ok(first)
    }
}

struct TaggedStructMapAccess<'a, 'b> {
    de: &'b mut TaggedEventDeserializer<'a>,
}

impl<'de> de::MapAccess<'de> for TaggedStructMapAccess<'_, '_> {
    type Error = EventError;

    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        loop {
            match self.de.events.first() {
                Some(SerEvent::StructEnd) => return Ok(None),
                Some(SerEvent::SkipField(_)) => {
                    self.de.next_event()?;
                }
                Some(SerEvent::Field(key)) => {
                    let key = *key;
                    self.de.next_event()?;
                    return seed
                        .deserialize(de::value::StrDeserializer::<EventError>::new(key))
                        .map(Some);
                }
                other => {
                    return Err(EventError(format!("expected field event, got {other:?}")));
                }
            }
        }
    }

    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        seed.deserialize(&mut *self.de)
    }
}

struct TaggedMapAccess<'a, 'b> {
    de: &'b mut TaggedEventDeserializer<'a>,
}

impl<'de> de::MapAccess<'de> for TaggedMapAccess<'_, '_> {
    type Error = EventError;

    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        match self.de.events.first() {
            Some(SerEvent::MapEnd) => Ok(None),
            Some(_) => seed.deserialize(&mut *self.de).map(Some),
            None => Err(EventError("unexpected end of map".to_string())),
        }
    }

    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        seed.deserialize(&mut *self.de)
    }
}

struct TaggedSeqAccess<'a, 'b> {
    de: &'b mut TaggedEventDeserializer<'a>,
}

impl<'de> de::SeqAccess<'de> for TaggedSeqAccess<'_, '_> {
    type Error = EventError;

    fn next_element_seed<T>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        match self.de.events.first() {
            Some(SerEvent::SeqEnd) => Ok(None),
            Some(_) => seed.deserialize(&mut *self.de).map(Some),
            None => Err(EventError("unexpected end of seq".to_string())),
        }
    }
}

struct TaggedEnumAccess<'a> {
    variant: &'a str,
}

impl<'de> de::EnumAccess<'de> for TaggedEnumAccess<'_> {
    type Error = EventError;
    type Variant = Self;

    fn variant_seed<V>(self, seed: V) -> Result<(V::Value, Self::Variant), Self::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        let val = seed.deserialize(de::value::StrDeserializer::<EventError>::new(self.variant))?;
        Ok((val, self))
    }
}

impl<'de> de::VariantAccess<'de> for TaggedEnumAccess<'_> {
    type Error = EventError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn newtype_variant_seed<T>(self, _seed: T) -> Result<T::Value, Self::Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        unexpected_type()
    }

    fn tuple_variant<V>(self, _len: usize, _visitor: V) -> Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        unexpected_type()
    }

    fn struct_variant<V>(
        self,
        _fields: &'static [&'static str],
        _visitor: V,
    ) -> Result<V::Value, Self::Error>
    where
        V: de::Visitor<'de>,
    {
        unexpected_type()
    }
}

impl<'de> de::Deserializer<'de> for &mut TaggedEventDeserializer<'_> {
    type Error = EventError;

    fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.events.first() {
            Some(SerEvent::Bool(_)) => self.deserialize_bool(visitor),
            Some(SerEvent::I64(_)) => self.deserialize_i64(visitor),
            Some(SerEvent::U32(_)) => self.deserialize_u32(visitor),
            Some(SerEvent::U64(_)) => self.deserialize_u64(visitor),
            Some(SerEvent::F64Bits(_)) => self.deserialize_f64(visitor),
            Some(SerEvent::Str(_)) => self.deserialize_string(visitor),
            Some(SerEvent::Unit) => {
                self.next_event()?;
                visitor.visit_unit()
            }
            Some(SerEvent::UnitVariant(_, _, variant)) => {
                let variant = *variant;
                self.next_event()?;
                visitor.visit_str(variant)
            }
            Some(SerEvent::SeqStart(_)) => self.deserialize_seq(visitor),
            Some(SerEvent::MapStart(_)) => self.deserialize_map(visitor),
            Some(SerEvent::StructStart(_, _)) => {
                self.next_event()?;
                let val = visitor.visit_map(TaggedStructMapAccess { de: self })?;
                match self.next_event()? {
                    SerEvent::StructEnd => Ok(val),
                    other => Err(EventError(format!("expected StructEnd, got {other:?}"))),
                }
            }
            other => Err(EventError(format!("unexpected event in any: {other:?}"))),
        }
    }

    fn deserialize_bool<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::Bool(v) => visitor.visit_bool(*v),
            other => Err(EventError(format!("expected bool, got {other:?}"))),
        }
    }

    fn deserialize_i64<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::I64(v) => visitor.visit_i64(*v),
            other => Err(EventError(format!("expected i64, got {other:?}"))),
        }
    }

    fn deserialize_u32<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::U32(v) => visitor.visit_u32(*v),
            other => Err(EventError(format!("expected u32, got {other:?}"))),
        }
    }

    fn deserialize_u64<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::U64(v) => visitor.visit_u64(*v),
            other => Err(EventError(format!("expected u64, got {other:?}"))),
        }
    }

    fn deserialize_f64<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::F64Bits(bits) => visitor.visit_f64(f64::from_bits(*bits)),
            other => Err(EventError(format!("expected f64, got {other:?}"))),
        }
    }

    fn deserialize_str<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::Str(v) => visitor.visit_str(v),
            other => Err(EventError(format!("expected str, got {other:?}"))),
        }
    }

    fn deserialize_string<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_option<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::Some => visitor.visit_some(self),
            SerEvent::None => visitor.visit_none(),
            other => Err(EventError(format!("missing Option tag, got {other:?}"))),
        }
    }

    fn deserialize_seq<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::SeqStart(_) => {}
            other => return Err(EventError(format!("expected SeqStart, got {other:?}"))),
        }
        let val = visitor.visit_seq(TaggedSeqAccess { de: self })?;
        match self.next_event()? {
            SerEvent::SeqEnd => Ok(val),
            other => Err(EventError(format!("expected SeqEnd, got {other:?}"))),
        }
    }

    fn deserialize_map<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::MapStart(_) => {}
            other => return Err(EventError(format!("expected MapStart, got {other:?}"))),
        }
        let val = visitor.visit_map(TaggedMapAccess { de: self })?;
        match self.next_event()? {
            SerEvent::MapEnd => Ok(val),
            other => Err(EventError(format!("expected MapEnd, got {other:?}"))),
        }
    }

    fn deserialize_struct<V: de::Visitor<'de>>(
        self,
        name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::StructStart(actual, _) if *actual == name => {}
            other => return Err(EventError(format!("expected struct {name}, got {other:?}"))),
        }
        let val = visitor.visit_map(TaggedStructMapAccess { de: self })?;
        match self.next_event()? {
            SerEvent::StructEnd => Ok(val),
            other => Err(EventError(format!("expected StructEnd, got {other:?}"))),
        }
    }

    fn deserialize_enum<V: de::Visitor<'de>>(
        self,
        name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::UnitVariant(actual, _, variant) if *actual == name => {
                visitor.visit_enum(TaggedEnumAccess { variant })
            }
            other => Err(EventError(format!(
                "expected UnitVariant for {name}, got {other:?}"
            ))),
        }
    }

    serde::forward_to_deserialize_any! {
        i8 i16 i32 i128 u8 u16 u128 f32 char bytes byte_buf unit unit_struct
        newtype_struct tuple tuple_struct identifier ignored_any
    }
}

fn deserialize_tagged<T: for<'de> Deserialize<'de>>(events: &[SerEvent]) -> Result<T, EventError> {
    let mut de = TaggedEventDeserializer { events };
    let val = T::deserialize(&mut de)?;
    if !de.events.is_empty() {
        return Err(EventError(format!("trailing events: {:?}", de.events)));
    }
    Ok(val)
}

#[test]
fn generate_response_direct_serialize_matches_field_order_skip_none_and_serde_events() {
    let reasons = [
        GenerateFinishReason::Stop {
            finish_type: GenerateFinishType::Stop,
        },
        GenerateFinishReason::Stop {
            finish_type: GenerateFinishType::Length,
        },
        GenerateFinishReason::Length {
            finish_type: GenerateFinishType::Length,
            length: 0,
        },
        GenerateFinishReason::Length {
            finish_type: GenerateFinishType::Stop,
            length: u32::MAX,
        },
        GenerateFinishReason::Other(Value::Null),
        GenerateFinishReason::Other(json!("abort")),
        GenerateFinishReason::Other(json!({"type": "abort", "code": 499})),
    ];

    for pmask in 0u8..2 {
        for mmask in 0u8..16 {
            let reason = &reasons[usize::from(pmask * 3 + (mmask % 7)) % reasons.len()];
            let resp = GenerateResponse {
                text: if mmask == 0 {
                    String::new()
                } else {
                    "Paris.".to_string()
                },
                output_ids: match mmask % 3 {
                    0 => vec![],
                    1 => vec![42],
                    _ => vec![3681, 13, u32::MAX],
                },
                prompt_token_ids: (pmask != 0).then(|| Arc::from([101, 202])),
                meta_info: GenerateMetaInfo {
                    id: "gen-1".to_string(),
                    finish_reason: reason.clone(),
                    prompt_tokens: 6,
                    weight_version: "default".to_string(),
                    input_token_logprobs: (mmask & 1 != 0)
                        .then(|| vec![vec![None, Some(-0.5)], vec![]]),
                    input_token_ids_logprobs: None,
                    output_token_logprobs: (mmask & 2 != 0)
                        .then(|| vec![vec![Some(-0.125), Some(0.0)]]),
                    completion_tokens: 2,
                    cached_tokens: 0,
                    reasoning_tokens: (mmask & 4 != 0).then_some(if pmask == 0 { 0 } else { 19 }),
                    e2e_latency: 0.015,
                    matched_stop: (mmask & 8 != 0).then(|| {
                        if pmask == 0 {
                            json!("</s>")
                        } else {
                            json!(151645)
                        }
                    }),
                },
            };

            let finish_json = match &resp.meta_info.finish_reason {
                GenerateFinishReason::Stop {
                    finish_type: GenerateFinishType::Stop,
                } => r#"{"type":"stop"}"#.to_string(),
                GenerateFinishReason::Stop {
                    finish_type: GenerateFinishType::Length,
                } => r#"{"type":"length"}"#.to_string(),
                GenerateFinishReason::Length {
                    finish_type: GenerateFinishType::Length,
                    length,
                } => format!(r#"{{"type":"length","length":{length}}}"#),
                GenerateFinishReason::Length {
                    finish_type: GenerateFinishType::Stop,
                    length,
                } => format!(r#"{{"type":"stop","length":{length}}}"#),
                GenerateFinishReason::Other(v) => serde_json::to_string(v).unwrap(),
            };

            let mut meta_entries = vec![
                ("id", r#""gen-1""#.to_string()),
                ("finish_reason", finish_json),
                ("prompt_tokens", "6".to_string()),
                ("weight_version", r#""default""#.to_string()),
            ];
            if let Some(ref lp) = resp.meta_info.input_token_logprobs {
                meta_entries.push(("input_token_logprobs", serde_json::to_string(lp).unwrap()));
            }
            if let Some(ref lp) = resp.meta_info.output_token_logprobs {
                meta_entries.push(("output_token_logprobs", serde_json::to_string(lp).unwrap()));
            }
            meta_entries.push(("completion_tokens", "2".to_string()));
            meta_entries.push(("cached_tokens", "0".to_string()));
            if let Some(v) = resp.meta_info.reasoning_tokens {
                meta_entries.push(("reasoning_tokens", v.to_string()));
            }
            meta_entries.push(("e2e_latency", "0.015".to_string()));
            if let Some(ref stop) = resp.meta_info.matched_stop {
                meta_entries.push(("matched_stop", serde_json::to_string(stop).unwrap()));
            }
            let meta_json = expected_object(&meta_entries);

            let mut resp_entries = vec![
                ("text", serde_json::to_string(&resp.text).unwrap()),
                (
                    "output_ids",
                    serde_json::to_string(&resp.output_ids).unwrap(),
                ),
            ];
            if let Some(ref ids) = resp.prompt_token_ids {
                resp_entries.push(("prompt_token_ids", serde_json::to_string(ids).unwrap()));
            }
            resp_entries.push(("meta_info", meta_json));

            assert_wire_and_value_parity(&resp, &expected_object(&resp_entries)).unwrap();
            assert_eq!(
                record_events(&resp).unwrap(),
                expected_response_events(&resp).unwrap()
            );
        }
    }

    for (reason, expected_json) in [
        (
            GenerateFinishReason::Stop {
                finish_type: GenerateFinishType::Stop,
            },
            r#"{"type":"stop"}"#,
        ),
        (
            GenerateFinishReason::Length {
                finish_type: GenerateFinishType::Length,
                length: 128,
            },
            r#"{"type":"length","length":128}"#,
        ),
        (GenerateFinishReason::Other(Value::Null), "null"),
        (
            GenerateFinishReason::Other(json!({"type": "abort", "code": 499})),
            r#"{"type":"abort","code":499}"#,
        ),
    ] {
        assert_wire_and_value_parity(&reason, expected_json).unwrap();
        let mut expected = Vec::new();
        push_finish_reason_events(&mut expected, &reason).unwrap();
        assert_eq!(record_events(&reason).unwrap(), expected);
    }

    // Schema omits Option<T> fields from required on GenerateResponse and GenerateMetaInfo.
    for (schema, required, optional) in [
        (
            serde_json::to_value(schemars::schema_for!(GenerateResponse)).unwrap(),
            &["text", "output_ids", "meta_info"][..],
            &["prompt_token_ids"][..],
        ),
        (
            serde_json::to_value(schemars::schema_for!(GenerateMetaInfo)).unwrap(),
            &[
                "id",
                "finish_reason",
                "prompt_tokens",
                "weight_version",
                "completion_tokens",
                "cached_tokens",
                "e2e_latency",
            ][..],
            &[
                "input_token_logprobs",
                "input_token_ids_logprobs",
                "output_token_logprobs",
                "reasoning_tokens",
                "matched_stop",
            ][..],
        ),
    ] {
        let req = schema["required"].as_array().unwrap();
        for key in required {
            assert!(req.contains(&json!(key)), "missing required {key}");
        }
        for key in optional {
            assert!(!req.contains(&json!(key)), "unexpected required {key}");
        }
    }
}

#[test]
fn generate_response_round_trip_option_and_variant_tagged_serde_format() {
    let full = GenerateResponse {
        text: "Hello \"world\"\nline2".to_string(),
        output_ids: vec![3681, 13, 42],
        prompt_token_ids: Some(Arc::from([101, 202, 303])),
        meta_info: GenerateMetaInfo {
            id: "gen-full".to_string(),
            finish_reason: GenerateFinishReason::Length {
                finish_type: GenerateFinishType::Length,
                length: 256,
            },
            prompt_tokens: 128,
            weight_version: "v2".to_string(),
            input_token_logprobs: Some(vec![vec![None, Some(-0.25)]]),
            input_token_ids_logprobs: Some(vec![None]),
            output_token_logprobs: Some(vec![vec![Some(-0.1), None]]),
            completion_tokens: 16,
            cached_tokens: 64,
            reasoning_tokens: Some(42),
            e2e_latency: 0.125,
            matched_stop: Some(json!("</s>")),
        },
    };
    let events = record_events(&full).unwrap();
    let rt: GenerateResponse = deserialize_tagged(&events).unwrap();
    assert_eq!(record_events(&rt).unwrap(), events);

    let stop_events = record_events(&GenerateFinishReason::Stop {
        finish_type: GenerateFinishType::Stop,
    })
    .unwrap();
    let stop_rt: GenerateFinishReason = deserialize_tagged(&stop_events).unwrap();
    assert_eq!(record_events(&stop_rt).unwrap(), stop_events);

    let len_type_events = record_events(&GenerateFinishType::Length).unwrap();
    let len_type_rt: GenerateFinishType = deserialize_tagged(&len_type_events).unwrap();
    assert_eq!(record_events(&len_type_rt).unwrap(), len_type_events);

    // Stripping Option::Some tags must fail option-tagged deserialization.
    let untagged: Vec<SerEvent> = events
        .into_iter()
        .filter(|event| !matches!(event, SerEvent::Some))
        .collect();
    assert!(deserialize_tagged::<GenerateResponse>(&untagged).is_err());
}
