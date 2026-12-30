use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    common::{
        CompletionTokensDetails, GenerationRequest, PromptTokenUsageInfo, SecondSend, Usage,
        UsageInfo,
    },
    completion::CompletionRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    rerank::RerankRequest,
    responses::ResponsesRequest,
};
use serde::{de, de::DeserializeOwned, ser, Deserialize, Serialize};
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

#[derive(Debug, PartialEq, Eq)]
enum SerEvent {
    StructStart(&'static str, usize),
    Field(&'static str),
    SkipField(&'static str),
    Some,
    U32(u32),
    StructEnd,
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

struct ExactLenSerializer<'a> {
    hr: bool,
    events: &'a mut Vec<SerEvent>,
}

struct ExactLenStruct<'a> {
    hr: bool,
    events: &'a mut Vec<SerEvent>,
    expected: usize,
    actual: usize,
}

impl ser::SerializeStruct for ExactLenStruct<'_> {
    type Ok = ();
    type Error = EventError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.actual += 1;
        self.events.push(SerEvent::Field(key));
        value.serialize(ExactLenSerializer {
            hr: self.hr,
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

impl<'a> ser::Serializer for ExactLenSerializer<'a> {
    type Ok = ();
    type Error = EventError;
    type SerializeSeq = ser::Impossible<(), EventError>;
    type SerializeTuple = ser::Impossible<(), EventError>;
    type SerializeTupleStruct = ser::Impossible<(), EventError>;
    type SerializeTupleVariant = ser::Impossible<(), EventError>;
    type SerializeMap = ser::Impossible<(), EventError>;
    type SerializeStruct = ExactLenStruct<'a>;
    type SerializeStructVariant = ser::Impossible<(), EventError>;

    fn is_human_readable(&self) -> bool {
        self.hr
    }

    fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
        self.events.push(SerEvent::U32(v));
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), Self::Error> {
        self.events.push(SerEvent::Some);
        v.serialize(self)
    }

    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.events.push(SerEvent::StructStart(name, len));
        Ok(ExactLenStruct {
            hr: self.hr,
            events: self.events,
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

fn record_events_mode<T: Serialize>(value: &T, hr: bool) -> Result<Vec<SerEvent>, EventError> {
    let mut events = Vec::new();
    value.serialize(ExactLenSerializer {
        hr,
        events: &mut events,
    })?;
    Ok(events)
}

fn record_events<T: Serialize>(value: &T) -> Result<Vec<SerEvent>, EventError> {
    record_events_mode(value, true)
}

fn push_opt_u32(events: &mut Vec<SerEvent>, key: &'static str, value: Option<u32>) {
    if let Some(v) = value {
        events.push(SerEvent::Field(key));
        events.push(SerEvent::Some);
        events.push(SerEvent::U32(v));
    } else {
        events.push(SerEvent::SkipField(key));
    }
}

fn push_completion_details_events(events: &mut Vec<SerEvent>, details: &CompletionTokensDetails) {
    let len = usize::from(details.reasoning_tokens.is_some())
        + usize::from(details.audio_tokens.is_some())
        + usize::from(details.accepted_prediction_tokens.is_some())
        + usize::from(details.rejected_prediction_tokens.is_some())
        + usize::from(details.text_tokens.is_some());
    events.push(SerEvent::StructStart("CompletionTokensDetails", len));
    push_opt_u32(events, "reasoning_tokens", details.reasoning_tokens);
    push_opt_u32(events, "audio_tokens", details.audio_tokens);
    push_opt_u32(
        events,
        "accepted_prediction_tokens",
        details.accepted_prediction_tokens,
    );
    push_opt_u32(
        events,
        "rejected_prediction_tokens",
        details.rejected_prediction_tokens,
    );
    push_opt_u32(events, "text_tokens", details.text_tokens);
    events.push(SerEvent::StructEnd);
}

fn push_prompt_details_events(events: &mut Vec<SerEvent>, info: &PromptTokenUsageInfo) {
    let len = 1
        + usize::from(info.audio_tokens.is_some())
        + usize::from(info.text_tokens.is_some())
        + usize::from(info.image_tokens.is_some())
        + usize::from(info.cache_write_tokens.is_some());
    events.push(SerEvent::StructStart("PromptTokenUsageInfo", len));
    events.push(SerEvent::Field("cached_tokens"));
    events.push(SerEvent::U32(info.cached_tokens));
    push_opt_u32(events, "audio_tokens", info.audio_tokens);
    push_opt_u32(events, "text_tokens", info.text_tokens);
    push_opt_u32(events, "image_tokens", info.image_tokens);
    push_opt_u32(events, "cache_write_tokens", info.cache_write_tokens);
    events.push(SerEvent::StructEnd);
}

fn expected_usage_info_events(info: &UsageInfo) -> Vec<SerEvent> {
    let len = 3
        + usize::from(info.reasoning_tokens.is_some())
        + usize::from(info.prompt_tokens_details.is_some());
    let mut events = vec![
        SerEvent::StructStart("UsageInfo", len),
        SerEvent::Field("prompt_tokens"),
        SerEvent::U32(info.prompt_tokens),
        SerEvent::Field("completion_tokens"),
        SerEvent::U32(info.completion_tokens),
        SerEvent::Field("total_tokens"),
        SerEvent::U32(info.total_tokens),
    ];
    push_opt_u32(&mut events, "reasoning_tokens", info.reasoning_tokens);
    if let Some(ref details) = info.prompt_tokens_details {
        events.push(SerEvent::Field("prompt_tokens_details"));
        events.push(SerEvent::Some);
        push_prompt_details_events(&mut events, details);
    } else {
        events.push(SerEvent::SkipField("prompt_tokens_details"));
    }
    events.push(SerEvent::StructEnd);
    events
}

fn expected_usage_events(usage: &Usage, expected_len: usize) -> Vec<SerEvent> {
    let mut events = vec![
        SerEvent::StructStart("Usage", expected_len),
        SerEvent::Field("prompt_tokens"),
        SerEvent::U32(usage.prompt_tokens),
        SerEvent::Field("completion_tokens"),
        SerEvent::U32(usage.completion_tokens),
        SerEvent::Field("total_tokens"),
        SerEvent::U32(usage.total_tokens),
    ];
    if let Some(ref details) = usage.prompt_tokens_details {
        events.push(SerEvent::Field("prompt_tokens_details"));
        events.push(SerEvent::Some);
        push_prompt_details_events(&mut events, details);
    } else {
        events.push(SerEvent::SkipField("prompt_tokens_details"));
    }
    if let Some(ref details) = usage.completion_tokens_details {
        events.push(SerEvent::Field("completion_tokens_details"));
        events.push(SerEvent::Some);
        push_completion_details_events(&mut events, details);
    } else {
        events.push(SerEvent::SkipField("completion_tokens_details"));
    }
    events.push(SerEvent::StructEnd);
    events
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

struct EventSeqAccess<'a, 'b> {
    de: &'b mut TaggedEventDeserializer<'a>,
}

impl<'de> de::SeqAccess<'de> for EventSeqAccess<'_, '_> {
    type Error = EventError;

    fn next_element_seed<T>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        match self.de.events.first() {
            Some(SerEvent::StructEnd) => Ok(None),
            Some(SerEvent::Field(_)) => {
                self.de.next_event()?;
                seed.deserialize(&mut *self.de).map(Some)
            }
            other => Err(EventError(format!("expected field event, got {other:?}"))),
        }
    }
}

impl<'de> de::Deserializer<'de> for &mut TaggedEventDeserializer<'_> {
    type Error = EventError;

    fn deserialize_any<V: de::Visitor<'de>>(self, _visitor: V) -> Result<V::Value, Self::Error> {
        Err(EventError(
            "unexpected deserialize_any on tagged stream".to_string(),
        ))
    }

    fn deserialize_u32<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::U32(v) => visitor.visit_u32(*v),
            other => Err(EventError(format!("expected u32, got {other:?}"))),
        }
    }

    fn deserialize_option<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.next_event()? {
            SerEvent::Some => visitor.visit_some(self),
            other => Err(EventError(format!(
                "missing Option::Some tag, got {other:?}"
            ))),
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
        let val = visitor.visit_seq(EventSeqAccess { de: self })?;
        match self.next_event()? {
            SerEvent::StructEnd => Ok(val),
            other => Err(EventError(format!("expected StructEnd, got {other:?}"))),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct newtype_struct seq tuple
        tuple_struct map enum identifier ignored_any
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
        let mut expected = Vec::new();
        push_completion_details_events(&mut expected, &details);
        assert_eq!(record_events(&details).unwrap(), expected);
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
        let mut expected = Vec::new();
        push_prompt_details_events(&mut expected, &info);
        assert_eq!(record_events(&info).unwrap(), expected);
    }

    for mask in 0u8..4 {
        let prompt_details = (mask & 2 != 0).then_some(PromptTokenUsageInfo {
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
            prompt_tokens_details: prompt_details,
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
        assert_eq!(
            record_events(&info).unwrap(),
            expected_usage_info_events(&info)
        );
    }

    let complete = Usage::from_counts(18, 9).with_complete_details();
    assert_wire_and_value_parity(
        &complete,
        r#"{"prompt_tokens":18,"completion_tokens":9,"total_tokens":27,"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":0,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}}"#,
    )
    .unwrap();
    assert_eq!(
        record_events(&complete).unwrap(),
        expected_usage_events(&complete, 5)
    );

    let bare = Usage::from_counts(5, 6);
    assert_wire_and_value_parity(
        &bare,
        r#"{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}"#,
    )
    .unwrap();
    assert_eq!(
        record_events(&bare).unwrap(),
        expected_usage_events(&bare, 3)
    );

    let prompt_only = Usage::from_counts(5, 6).with_cached_tokens(2);
    assert_wire_and_value_parity(
        &prompt_only,
        r#"{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11,"prompt_tokens_details":{"cached_tokens":2}}"#,
    )
    .unwrap();
    assert_eq!(
        record_events(&prompt_only).unwrap(),
        expected_usage_events(&prompt_only, 4)
    );

    let completion_only = Usage::from_counts(5, 6).with_reasoning_tokens(3);
    assert_wire_and_value_parity(
        &completion_only,
        r#"{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11,"completion_tokens_details":{"reasoning_tokens":3}}"#,
    )
    .unwrap();
    assert_eq!(
        record_events(&completion_only).unwrap(),
        expected_usage_events(&completion_only, 4)
    );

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
    assert_eq!(
        record_events(&full).unwrap(),
        expected_usage_events(&full, 5)
    );
}

#[test]
fn usage_and_token_details_round_trip_option_tagged_serde_format() {
    let prompt = PromptTokenUsageInfo {
        cached_tokens: 10,
        audio_tokens: Some(1),
        text_tokens: Some(2),
        image_tokens: Some(3),
        cache_write_tokens: Some(4),
    };
    let completion = CompletionTokensDetails {
        reasoning_tokens: Some(8),
        audio_tokens: Some(0),
        accepted_prediction_tokens: Some(3),
        rejected_prediction_tokens: Some(2),
        text_tokens: Some(11),
    };
    let usage_info = UsageInfo {
        prompt_tokens: 16,
        completion_tokens: 8,
        total_tokens: 24,
        reasoning_tokens: Some(5),
        prompt_tokens_details: Some(prompt.clone()),
    };
    let usage = Usage {
        prompt_tokens: 64,
        completion_tokens: 24,
        total_tokens: 88,
        prompt_tokens_details: Some(prompt.clone()),
        completion_tokens_details: Some(completion.clone()),
    };

    let prompt_events = record_events(&prompt).unwrap();
    let prompt_rt: PromptTokenUsageInfo = deserialize_tagged(&prompt_events).unwrap();
    assert_eq!(record_events(&prompt_rt).unwrap(), prompt_events);

    let completion_events = record_events(&completion).unwrap();
    let completion_rt: CompletionTokensDetails = deserialize_tagged(&completion_events).unwrap();
    assert_eq!(record_events(&completion_rt).unwrap(), completion_events);

    let usage_info_events = record_events(&usage_info).unwrap();
    let usage_info_rt: UsageInfo = deserialize_tagged(&usage_info_events).unwrap();
    assert_eq!(record_events(&usage_info_rt).unwrap(), usage_info_events);

    let usage_events = record_events(&usage).unwrap();
    let usage_rt: Usage = deserialize_tagged(&usage_events).unwrap();
    assert_eq!(record_events(&usage_rt).unwrap(), usage_events);

    let untagged: Vec<SerEvent> = completion_events
        .into_iter()
        .filter(|event| !matches!(event, SerEvent::Some))
        .collect();
    assert!(deserialize_tagged::<CompletionTokensDetails>(&untagged).is_err());
}

#[test]
fn slotted_usage_callers_match_standalone_serde_events_hr_and_bin() {
    use openai_protocol::{
        chat::ChatCompletionResponse, classify::ClassifyResponse, completion::CompletionResponse,
        embedding::EmbeddingResponse, rerank::RerankResponse,
    };

    struct IgnoreSer {
        hr: bool,
    }
    struct IgnoreCompound;
    impl ser::SerializeSeq for IgnoreCompound {
        type Ok = ();
        type Error = EventError;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), EventError> {
            Ok(())
        }
        fn end(self) -> Result<(), EventError> {
            Ok(())
        }
    }
    impl ser::SerializeMap for IgnoreCompound {
        type Ok = ();
        type Error = EventError;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), EventError> {
            Ok(())
        }
        fn end(self) -> Result<(), EventError> {
            Ok(())
        }
    }
    impl ser::SerializeStruct for IgnoreCompound {
        type Ok = ();
        type Error = EventError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            _: &'static str,
            _: &T,
        ) -> Result<(), EventError> {
            Ok(())
        }
        fn end(self) -> Result<(), EventError> {
            Ok(())
        }
    }
    impl ser::Serializer for IgnoreSer {
        type Ok = ();
        type Error = EventError;
        type SerializeSeq = IgnoreCompound;
        type SerializeTuple = ser::Impossible<(), EventError>;
        type SerializeTupleStruct = ser::Impossible<(), EventError>;
        type SerializeTupleVariant = ser::Impossible<(), EventError>;
        type SerializeMap = IgnoreCompound;
        type SerializeStruct = IgnoreCompound;
        type SerializeStructVariant = ser::Impossible<(), EventError>;
        fn is_human_readable(&self) -> bool {
            self.hr
        }
        fn serialize_bool(self, _: bool) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_i8(self, _: i8) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_i16(self, _: i16) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_i32(self, _: i32) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_i64(self, _: i64) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_u8(self, _: u8) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_u16(self, _: u16) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_u32(self, _: u32) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_u64(self, _: u64) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_f32(self, _: f32) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_f64(self, _: f64) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_char(self, _: char) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_str(self, _: &str) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_none(self) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_unit(self) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<(), EventError> {
            Ok(())
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<IgnoreCompound, EventError> {
            Ok(IgnoreCompound)
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, EventError> {
            unexpected_type()
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, EventError> {
            unexpected_type()
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, EventError> {
            unexpected_type()
        }
        fn serialize_map(self, _: Option<usize>) -> Result<IgnoreCompound, EventError> {
            Ok(IgnoreCompound)
        }
        fn serialize_struct(self, _: &'static str, _: usize) -> Result<IgnoreCompound, EventError> {
            Ok(IgnoreCompound)
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, EventError> {
            unexpected_type()
        }
    }

    struct CaptureUsage<'a> {
        hr: bool,
        events: &'a mut Vec<SerEvent>,
        saw_none: &'a mut bool,
    }
    struct CaptureUsageStruct<'a> {
        hr: bool,
        events: &'a mut Vec<SerEvent>,
        saw_none: &'a mut bool,
    }
    struct OptOrExact<'a> {
        hr: bool,
        events: &'a mut Vec<SerEvent>,
        saw_none: &'a mut bool,
    }
    impl<'a> ser::Serializer for OptOrExact<'a> {
        type Ok = ();
        type Error = EventError;
        type SerializeSeq = ser::Impossible<(), EventError>;
        type SerializeTuple = ser::Impossible<(), EventError>;
        type SerializeTupleStruct = ser::Impossible<(), EventError>;
        type SerializeTupleVariant = ser::Impossible<(), EventError>;
        type SerializeMap = ser::Impossible<(), EventError>;
        type SerializeStruct = ExactLenStruct<'a>;
        type SerializeStructVariant = ser::Impossible<(), EventError>;
        fn is_human_readable(&self) -> bool {
            self.hr
        }
        fn serialize_none(self) -> Result<(), EventError> {
            *self.saw_none = true;
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), EventError> {
            self.events.push(SerEvent::Some);
            value.serialize(ExactLenSerializer {
                hr: self.hr,
                events: self.events,
            })
        }
        fn serialize_struct(
            self,
            name: &'static str,
            len: usize,
        ) -> Result<ExactLenStruct<'a>, EventError> {
            ExactLenSerializer {
                hr: self.hr,
                events: self.events,
            }
            .serialize_struct(name, len)
        }
        fn serialize_bool(self, _: bool) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i8(self, _: i8) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i16(self, _: i16) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i32(self, _: i32) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i64(self, _: i64) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u8(self, _: u8) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u16(self, _: u16) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u32(self, _: u32) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u64(self, _: u64) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_f32(self, _: f32) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_f64(self, _: f64) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_char(self, _: char) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_str(self, _: &str) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_unit(self) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, EventError> {
            unexpected_type()
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, EventError> {
            unexpected_type()
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, EventError> {
            unexpected_type()
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, EventError> {
            unexpected_type()
        }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, EventError> {
            unexpected_type()
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, EventError> {
            unexpected_type()
        }
    }
    impl ser::SerializeStruct for CaptureUsageStruct<'_> {
        type Ok = ();
        type Error = EventError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), EventError> {
            if key == "usage" {
                value.serialize(OptOrExact {
                    hr: self.hr,
                    events: self.events,
                    saw_none: self.saw_none,
                })
            } else {
                value.serialize(IgnoreSer { hr: self.hr })
            }
        }
        fn end(self) -> Result<(), EventError> {
            Ok(())
        }
    }
    impl<'a> ser::Serializer for CaptureUsage<'a> {
        type Ok = ();
        type Error = EventError;
        type SerializeSeq = ser::Impossible<(), EventError>;
        type SerializeTuple = ser::Impossible<(), EventError>;
        type SerializeTupleStruct = ser::Impossible<(), EventError>;
        type SerializeTupleVariant = ser::Impossible<(), EventError>;
        type SerializeMap = ser::Impossible<(), EventError>;
        type SerializeStruct = CaptureUsageStruct<'a>;
        type SerializeStructVariant = ser::Impossible<(), EventError>;
        fn is_human_readable(&self) -> bool {
            self.hr
        }
        fn serialize_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<CaptureUsageStruct<'a>, EventError> {
            Ok(CaptureUsageStruct {
                hr: self.hr,
                events: self.events,
                saw_none: self.saw_none,
            })
        }
        fn serialize_bool(self, _: bool) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i8(self, _: i8) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i16(self, _: i16) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i32(self, _: i32) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_i64(self, _: i64) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u8(self, _: u8) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u16(self, _: u16) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u32(self, _: u32) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_u64(self, _: u64) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_f32(self, _: f32) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_f64(self, _: f64) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_char(self, _: char) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_str(self, _: &str) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_none(self) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_unit(self) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<(), EventError> {
            unexpected_type()
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, EventError> {
            unexpected_type()
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, EventError> {
            unexpected_type()
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, EventError> {
            unexpected_type()
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, EventError> {
            unexpected_type()
        }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, EventError> {
            unexpected_type()
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, EventError> {
            unexpected_type()
        }
    }

    fn capture<T: Serialize>(value: &T, hr: bool) -> (Vec<SerEvent>, bool) {
        let mut events = Vec::new();
        let mut saw_none = false;
        value
            .serialize(CaptureUsage {
                hr,
                events: &mut events,
                saw_none: &mut saw_none,
            })
            .unwrap();
        (events, saw_none)
    }

    let usages = [
        Usage::from_counts(18, 9),
        Usage::from_counts(18, 9).with_complete_details(),
        Usage {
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
        },
        Usage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            prompt_tokens_details: Some(PromptTokenUsageInfo {
                cached_tokens: 0,
                audio_tokens: None,
                text_tokens: None,
                image_tokens: None,
                cache_write_tokens: None,
            }),
            completion_tokens_details: Some(CompletionTokensDetails::default()),
        },
    ];

    for usage in &usages {
        let chat = ChatCompletionResponse {
            id: "c1".into(),
            object: "chat.completion".into(),
            created: 1,
            model: "m".into(),
            choices: vec![],
            usage: Some(usage.clone()),
            system_fingerprint: None,
            service_tier: "default".into(),
            prompt_text: None,
        };
        let comp = CompletionResponse {
            id: "c2".into(),
            object: "text_completion".into(),
            created: 1,
            model: "m".into(),
            choices: vec![],
            usage: Some(usage.clone()),
            system_fingerprint: None,
        };
        for hr in [true, false] {
            let mut expected = vec![SerEvent::Some];
            expected.extend(record_events_mode(usage, hr).unwrap());
            let (chat_ev, chat_none) = capture(&chat, hr);
            assert!(!chat_none);
            assert_eq!(chat_ev, expected, "chat hr={hr}");
            let (comp_ev, comp_none) = capture(&comp, hr);
            assert!(!comp_none);
            assert_eq!(comp_ev, expected, "comp hr={hr}");
        }
        assert_eq!(
            serde_json::to_value(&chat).unwrap()["usage"],
            serde_json::to_value(usage).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&comp).unwrap()["usage"],
            serde_json::to_value(usage).unwrap()
        );
    }

    let infos = [
        UsageInfo {
            prompt_tokens: 32,
            completion_tokens: 0,
            total_tokens: 32,
            reasoning_tokens: None,
            prompt_tokens_details: None,
        },
        UsageInfo {
            prompt_tokens: 320,
            completion_tokens: 12,
            total_tokens: 332,
            reasoning_tokens: Some(4),
            prompt_tokens_details: Some(PromptTokenUsageInfo {
                cached_tokens: 64,
                audio_tokens: Some(8),
                text_tokens: Some(128),
                image_tokens: Some(64),
                cache_write_tokens: Some(16),
            }),
        },
    ];
    for info in &infos {
        let embed = EmbeddingResponse {
            object: "list".into(),
            data: vec![],
            model: "m".into(),
            usage: info.clone(),
        };
        let rerank = RerankResponse {
            results: vec![],
            model: "m".into(),
            usage: Some(info.clone()),
            object: "list".into(),
            id: None,
            created: 1,
        };
        let classify = ClassifyResponse {
            id: "k1".into(),
            object: "list".into(),
            created: 1,
            model: "m".into(),
            data: vec![],
            usage: info.clone(),
        };
        for hr in [true, false] {
            let standalone = record_events_mode(info, hr).unwrap();
            let mut some_expected = vec![SerEvent::Some];
            some_expected.extend(record_events_mode(info, hr).unwrap());
            let (embed_ev, embed_none) = capture(&embed, hr);
            assert!(!embed_none);
            assert_eq!(embed_ev, standalone);
            let (rerank_ev, rerank_none) = capture(&rerank, hr);
            assert!(!rerank_none);
            assert_eq!(rerank_ev, some_expected);
            let (classify_ev, classify_none) = capture(&classify, hr);
            assert!(!classify_none);
            assert_eq!(classify_ev, standalone);
        }
        let info_val = serde_json::to_value(info).unwrap();
        assert_eq!(serde_json::to_value(&embed).unwrap()["usage"], info_val);
        assert_eq!(serde_json::to_value(&rerank).unwrap()["usage"], info_val);
        assert_eq!(serde_json::to_value(&classify).unwrap()["usage"], info_val);
    }

    let rerank_none = RerankResponse {
        results: vec![],
        model: "m".into(),
        usage: None,
        object: "list".into(),
        id: None,
        created: 1,
    };
    for hr in [true, false] {
        assert_eq!(capture(&rerank_none, hr), (vec![], true));
    }
    assert!(serde_json::to_value(&rerank_none).unwrap()["usage"].is_null());
}

#[test]
fn tool_and_function_parameters_deserialize_parity_with_serde_value() {
    use openai_protocol::common::{Function, Tool};
    use serde_json::Value;

    mod ref_model {
        use serde::{de, Deserialize, Serialize};
        use serde_json::{Map, Value};

        fn ref_params<'de, D: de::Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
            let v = Value::deserialize(d)?;
            Ok((!v.is_null()).then_some(v))
        }

        #[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
        pub(super) struct Function {
            pub(super) name: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub(super) description: Option<String>,
            #[serde(
                default,
                deserialize_with = "ref_params",
                skip_serializing_if = "Option::is_none"
            )]
            pub(super) parameters: Option<Value>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub(super) strict: Option<bool>,
            #[serde(flatten)]
            pub(super) extra: Map<String, Value>,
        }

        #[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
        pub(super) struct Tool {
            #[serde(rename = "type")]
            pub(super) tool_type: String,
            pub(super) function: Function,
        }
    }
    use ref_model::{Function as RefFunction, Tool as RefTool};

    let valid_tools = [
        r#"{"type":"function","function":{"name":"get_current_weather","description":"Get the current weather","parameters":{"type":"object","properties":{"location":{"type":"string","description":"City, state"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]}}}"#,
        r#"{"type":"function","function":{"name":"empty_obj","parameters":{}}}"#,
        r#"{"type":"function","function":{"name":"null_params","description":null,"parameters":null,"strict":null}}"#,
        r#"{"type":"function","function":{"name":"absent_params","strict":true}}"#,
        r#"{"type":"function","function":{"name":"one_key","parameters":{"a":1}}}"#,
        r#"{"type":"function","function":{"name":"four_keys","parameters":{"a":1,"b":2,"c":3,"d":4}}}"#,
        r#"{"type":"function","function":{"name":"six_keys","parameters":{"a":1,"b":2,"c":3,"d":4,"e":5,"f":{"x":[1,2,3,4],"y":[]}}}}"#,
        r#"{"type":"function","function":{"name":"dup_k1","parameters":{"a":1,"a":2}}}"#,
        r#"{"type":"function","function":{"name":"dup_k1_many","parameters":{"a":1,"a":2,"b":3,"a":4,"c":5,"b":6,"d":7}}}"#,
        r#"{"type":"function","function":{"name":"dup_k2","parameters":{"a":1,"b":2,"a":3}}}"#,
        r#"{"type":"function","function":{"name":"dup_k2_k1","parameters":{"a":1,"b":2,"b":3}}}"#,
        r#"{"type":"function","function":{"name":"dup_k3","parameters":{"a":1,"b":2,"c":3,"b":4,"d":5}}}"#,
        r#"{"type":"function","function":{"name":"scalars","parameters":{"n":null,"t":true,"f":false,"neg":-9223372036854775808,"big":18446744073709551615,"fl":0.25,"esc":"line\n\"q\"\u002d\ud83d\ude80","utf8":"你好 café","arr0":[],"arr1":["x"],"arr2":["x","y"],"arr3":["x","y","z"]}}}"#,
        r#"{"type":"function","ignored_tool_key":[1,{"k":"v"}],"function":{"strict":false,"extra_z":{"k":1},"parameters":{"type":"object"},"description":"reordered","name":"f_ext","extra_a":"hi"}}"#,
        r#"["function",{"name":"seq_tool","description":"from seq","parameters":{"type":"object"}}]"#,
    ];

    for raw in valid_tools {
        let got: Tool =
            serde_json::from_str(raw).unwrap_or_else(|e| panic!("Tool failed on {raw}: {e}"));
        let want: RefTool = serde_json::from_str(raw).unwrap();
        assert_eq!(
            serde_json::to_string(&got).unwrap(),
            serde_json::to_string(&want).unwrap(),
            "wire parity mismatch on {raw}"
        );
        let val: Value = serde_json::from_str(raw).unwrap();
        let got_val: Tool = serde_json::from_value(val.clone()).unwrap();
        let want_val: RefTool = serde_json::from_value(val).unwrap();
        assert_eq!(
            serde_json::to_string(&got_val).unwrap(),
            serde_json::to_string(&want_val).unwrap(),
            "from_value parity mismatch on {raw}"
        );
    }

    let mut deep = String::new();
    for _ in 0..48 {
        deep.push_str(r#"{"a":["#);
    }
    deep.push_str(r#""leaf""#);
    for _ in 0..48 {
        deep.push_str("]}");
    }
    let deep_fn = format!(r#"{{"name":"deep","parameters":{deep}}}"#);
    let got_deep: Function = serde_json::from_str(&deep_fn).unwrap();
    let want_deep: RefFunction = serde_json::from_str(&deep_fn).unwrap();
    assert_eq!(
        serde_json::to_string(&got_deep).unwrap(),
        serde_json::to_string(&want_deep).unwrap()
    );

    let invalid_tools = [
        r#"{"function":{"name":"f"}}"#,
        r#"{"type":"function"}"#,
        r#"{"type":"function","function":{}}"#,
        r#"{"type":"a","type":"b","function":{"name":"f"}}"#,
        r#"{"type":"function","function":{"name":"a"},"function":{"name":"b"}}"#,
        r#"{"type":"function","function":{"name":"a","name":"b"}}"#,
        r#"{"type":"function","function":{"name":"a","description":null,"description":null}}"#,
        r#"{"type":"function","function":{"name":"a","parameters":{},"parameters":{}}}"#,
        r#"{"type":"function","function":{"name":"a","strict":true,"strict":false}}"#,
        r#"{"type":123,"function":{"name":"a"}}"#,
        r#"{"type":"function","function":{"name":123}}"#,
        r#"{"type":"function","function":{"name":"a","description":123}}"#,
        r#"{"type":"function","function":{"name":"a","strict":"yes"}}"#,
        "[]",
        r#"["function"]"#,
    ];
    for raw in invalid_tools {
        let got_err = serde_json::from_str::<Tool>(raw).unwrap_err().to_string();
        let want_err = serde_json::from_str::<RefTool>(raw)
            .unwrap_err()
            .to_string();
        assert_eq!(got_err, want_err, "error parity mismatch on {raw}");
    }

    let sentinel_tools = [
        r#"{"type":"function","function":{"name":"raw_arr","parameters":{"$serde_json::private::RawValue":"[]"}}}"#,
        r#"{"type":"function","function":{"name":"raw_null","parameters":{"$serde_json::private::RawValue":"null"}}}"#,
        r#"{"type":"function","function":{"name":"raw_obj","parameters":{"$serde_json::private::RawValue":"{\"type\":\"object\"}"}}}"#,
        r#"{"type":"function","function":{"name":"raw_nested_map","parameters":{"type":"object","properties":{"x":{"$serde_json::private::RawValue":"[]"}}}}}"#,
        r#"{"type":"function","function":{"name":"raw_nested_arr","parameters":{"items":[{"$serde_json::private::RawValue":"{}"}]}}}"#,
        r#"{"type":"function","function":{"name":"raw_second_key","parameters":{"a":1,"$serde_json::private::RawValue":"[]"}}}"#,
        r#"{"type":"function","function":{"name":"raw_bad_json","parameters":{"$serde_json::private::RawValue":"not_json"}}}"#,
        r#"{"type":"function","function":{"name":"raw_bad_type","parameters":{"$serde_json::private::RawValue":123}}}"#,
        r#"{"type":"function","function":{"name":"raw_extra_key","parameters":{"$serde_json::private::RawValue":"[]","extra":1}}}"#,
        r#"{"type":"function","function":{"name":"num_sentinel","parameters":{"$serde_json::private::Number":"123"}}}"#,
        r#"{"type":"function","function":{"name":"other_private","parameters":{"$serde_json::private::Other":1,"b":2}}}"#,
    ];
    for raw in sentinel_tools {
        match (
            serde_json::from_str::<Tool>(raw),
            serde_json::from_str::<RefTool>(raw),
        ) {
            (Ok(got), Ok(want)) => assert_eq!(
                serde_json::to_string(&got).unwrap(),
                serde_json::to_string(&want).unwrap(),
                "sentinel wire parity mismatch on {raw}"
            ),
            (Err(ge), Err(we)) => assert_eq!(
                ge.to_string(),
                we.to_string(),
                "sentinel error parity mismatch on {raw}"
            ),
            (g, w) => panic!(
                "sentinel ok/err mismatch on {raw}: got={:?} want={:?}",
                g.is_ok(),
                w.is_ok()
            ),
        }
        if let Ok(val) = serde_json::from_str::<Value>(raw) {
            match (
                serde_json::from_value::<Tool>(val.clone()),
                serde_json::from_value::<RefTool>(val),
            ) {
                (Ok(got), Ok(want)) => assert_eq!(
                    serde_json::to_string(&got).unwrap(),
                    serde_json::to_string(&want).unwrap(),
                    "sentinel from_value parity mismatch on {raw}"
                ),
                (Err(ge), Err(we)) => assert_eq!(
                    ge.to_string(),
                    we.to_string(),
                    "sentinel from_value error parity mismatch on {raw}"
                ),
                (g, w) => panic!(
                    "sentinel from_value ok/err mismatch on {raw}: got={:?} want={:?}",
                    g.is_ok(),
                    w.is_ok()
                ),
            }
        }
    }

    let raw_value_enabled =
        serde_json::from_str::<Value>(r#"{"$serde_json::private::RawValue":"[]"}"#)
            .is_ok_and(|v| v.is_array());
    let chat_raw = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"$serde_json::private::RawValue":"[]"}}}]}"#;
    let chat_req: ChatCompletionRequest = serde_json::from_str(chat_raw).unwrap();
    if raw_value_enabled {
        assert!(
            validator::Validate::validate(&chat_req).is_err(),
            "with serde_json/raw_value enabled, RawValue array schema must fail ChatCompletionRequest::validate"
        );
    } else {
        assert!(validator::Validate::validate(&chat_req).is_ok());
    }
}

/// A request of text of each kind, where the text holds the names and the address of a tool server.
#[expect(clippy::unwrap_used, reason = "test helper")]
fn text_request(kind: &str, more: &Value) -> Value {
    let words = r#""mcp_servers": [{ "url": "https://mcp.example" }]"#;
    let turns = json!([{ "role": "user", "content": words }]);
    let mut body = match kind {
        "messages" => json!({ "model": "m", "max_tokens": 8, "messages": turns }),
        "chat" | "count tokens" => json!({ "model": "m", "messages": turns }),
        "completion" => json!({ "model": "m", "prompt": words }),
        "generate" => json!({ "model": "m", "text": words }),
        "rerank" => json!({ "model": "m", "query": words, "documents": [words] }),
        _ => json!({ "model": "m", "input": words }),
    };
    let fields = body.as_object_mut().unwrap();
    fields.extend(more.as_object().unwrap().clone());
    body
}

/// What a second send of `body` would do, and the body that is sent. `None` where it is refused.
fn judged(kind: &str, body: &Value) -> Option<(SecondSend, Value)> {
    fn asked<T>(body: &Value) -> Option<(SecondSend, Value)>
    where
        T: DeserializeOwned + Serialize + GenerationRequest,
    {
        let request: T = serde_json::from_value(body.clone()).ok()?;
        Some((request.second_send(), serde_json::to_value(&request).ok()?))
    }
    match kind {
        "messages" => asked::<CreateMessageRequest>(body),
        "chat" => asked::<ChatCompletionRequest>(body),
        "completion" => asked::<CompletionRequest>(body),
        "generate" => asked::<GenerateRequest>(body),
        "embedding" => asked::<EmbeddingRequest>(body),
        "classify" => asked::<ClassifyRequest>(body),
        "rerank" => asked::<RerankRequest>(body),
        "responses" => asked::<ResponsesRequest>(body),
        _ => asked::<CountMessageTokensRequest>(body),
    }
}

/// Each row is a kind of request and what is written over its request of text.
fn assert_second_sends(
    expected: SecondSend,
    rows: impl IntoIterator<Item = (&'static str, Value)>,
) {
    let answered = rows.into_iter().map(|(kind, more)| {
        let answer = judged(kind, &text_request(kind, &more)).map(|(answer, _)| answer);
        (answer != Some(expected)).then(|| format!("{kind}: {more}: {answer:?}"))
    });
    let wrong: Vec<_> = answered.flatten().collect();
    assert!(wrong.is_empty(), "not {expected:?}:\n{}", wrong.join("\n"));
}

/// The next request of a coding agent over Messages, with what it sends each time.
fn agents_messages_request() -> Value {
    json!({
        "model": "m",
        "max_tokens": 32000,
        "stream": true,
        "system": [
            { "type": "text", "text": "You are a coding agent." },
            { "type": "text", "text": "Tool rules.", "cache_control": { "type": "ephemeral" } }
        ],
        "messages": [
            { "role": "user", "content": [{ "type": "text", "text": "List the files." }] },
            { "role": "system", "content": [{ "type": "text", "text": "Workspace notes." }] },
            { "role": "assistant", "content": [
                { "type": "thinking", "thinking": "I should look.", "signature": "s" },
                { "type": "tool_use", "id": "toolu_1", "name": "Bash",
                    "input": { "command": "ls", "env": { "url": "https://files.example" } } }
            ] },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "toolu_1", "is_error": false,
                    "content": [{ "type": "text", "text": "main.rs" }, { "type": "image",
                        "source": { "type": "base64", "media_type": "image/png", "data": "AA==" } }],
                    "cache_control": { "type": "ephemeral" } }
            ] }
        ],
        "tools": [
            { "name": "Bash", "description": "Runs a command.", "eager_input_streaming": true,
                "input_schema": { "type": "object", "properties": { "command": { "type": "string" } } } },
            { "type": "custom", "name": "Read", "strict": true, "input_schema": { "type": "object" },
                "cache_control": { "type": "ephemeral" } }
        ],
        "tool_choice": { "type": "auto", "disable_parallel_tool_use": true },
        "metadata": { "user_id": "{\"device_id\":\"d\",\"session_id\":\"s\"}" },
        "thinking": { "type": "adaptive", "display": "updates" },
        "context_management": { "edits": [{ "type": "clear_thinking_20251015", "keep": "all" }] },
        "safeguards": [{ "type": "dangerous_tool_use", "classifier_context": { "v": 1 } }],
        "output_config": { "effort": "high" }
    })
}

fn agents_chat_request() -> Value {
    json!({
        "model": "m",
        "stream": true,
        "stream_options": { "include_usage": true },
        "messages": [
            { "role": "system", "content": "You are a coding agent." },
            { "role": "user", "content": [{ "type": "text", "text": "List the files." },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AA==",
                    "detail": "low", "max_long_side_pixel": 504 } }] },
            { "role": "assistant", "content": null, "reasoning_content": "I should look.",
                "tool_calls": [{ "id": "call_1", "type": "function",
                    "function": { "name": "bash", "arguments": "{\"command\":\"ls\"}" } }] },
            { "role": "tool", "tool_call_id": "call_1", "content": "main.rs" }
        ],
        "tools": [{ "type": "function", "function": { "name": "bash", "description": "Runs a command.",
            "strict": true, "parameters": { "type": "object", "properties": {} } } }],
        "tool_choice": { "type": "function", "function": { "name": "bash" } },
        "parallel_tool_calls": true,
        "reasoning_effort": "high",
        "chat_template_kwargs": { "enable_thinking": true },
        "response_format": { "type": "json_schema", "json_schema": { "name": "answer", "strict": true,
            "schema": { "type": "object" } } },
        "prompt_cache_key": "session-1",
        "user": "u"
    })
}

#[test]
fn text_with_sampling_and_tools_that_the_client_runs_is_harmless() {
    let sampling = json!({ "temperature": 0.5, "top_p": 0.9, "seed": 7, "stop": ["a", "b"], "n": 1,
        "frequency_penalty": 0.1, "max_tokens": 8 });
    assert_second_sends(
        SecondSend::Harmless,
        [
            ("chat", json!({ "thinking": { "effort": "high" } })),
            (
                "chat",
                json!({ "thinking": { "type": "enabled", "keep": "all" } }),
            ),
            ("chat", json!({ "thinking": { "keep": "all" } })),
            (
                "messages",
                json!({ "thinking": { "type": "between_tools" } }),
            ),
            ("messages", json!({})),
            (
                "messages",
                json!({ "system": "s", "stop_sequences": ["a"], "top_k": 4 }),
            ),
            (
                "messages",
                json!({ "thinking": { "type": "enabled", "budget_tokens": 1024 } }),
            ),
            (
                "messages",
                json!({ "output_config": { "format": { "type": "json_schema", "schema": {} } } }),
            ),
            ("chat", sampling.clone()),
            (
                "chat",
                json!({ "logprobs": true, "top_logprobs": 2, "response_format": { "type": "json_object" } }),
            ),
            (
                "chat",
                json!({ "cache_salt": "tenant", "priority": 1, "x_new": null, "container": null }),
            ),
            ("completion", sampling),
            (
                "completion",
                json!({ "prompt": ["a", "b"], "echo": true, "suffix": "c" }),
            ),
            (
                "completion",
                json!({ "prompt": [[1, 2], [3]], "background": false }),
            ),
            ("generate", json!({})),
            (
                "generate",
                json!({ "text": null, "input_ids": [[1, 2], [3]], "return_logprob": true }),
            ),
            (
                "generate",
                json!({ "sampling_params": { "temperature": 0, "max_new_tokens": 8, "stop": "a" } }),
            ),
        ],
    );
    for (kind, body) in [
        ("messages", agents_messages_request()),
        ("chat", agents_chat_request()),
    ] {
        let answer = judged(kind, &body).map(|(answer, _)| answer);
        assert_eq!(answer, Some(SecondSend::Harmless), "{kind}");
    }
}

/// All that both agents send, as fields that a completions request passes on unread. So each
/// object of it is judged as it was written, with no type that reads it first.
#[expect(clippy::unwrap_used, reason = "test helper")]
fn passed_on_request() -> Value {
    let mut body = text_request("completion", &agents_chat_request());
    let fields = body.as_object_mut().unwrap();
    for (name, mut value) in agents_messages_request().as_object().unwrap().clone() {
        match (fields.get_mut(&name), value.as_array_mut()) {
            (Some(Value::Array(own)), Some(more)) => own.append(more),
            (Some(_), _) => {}
            (None, _) => drop(fields.insert(name, value)),
        }
    }
    let format = json!({ "type": "json_schema", "schema": { "type": "object" } });
    fields.insert(
        "output_config".to_owned(),
        json!({ "effort": "high", "format": format }),
    );
    fields.insert("sampling_params".to_owned(), json!({ "temperature": 0 }));
    body
}

/// The path of each object of `value` but for those in which anything may stand.
fn objects(value: &Value, at: &str, found: &mut Vec<String>) {
    let free = ["/input", "/input_schema", "/parameters", "/schema"];
    match value {
        _ if free.iter().any(|free| at.ends_with(free)) => {}
        Value::Object(fields) => {
            found.push(at.to_owned());
            for (name, value) in fields {
                objects(value, &format!("{at}/{name}"), found);
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                objects(item, &format!("{at}/{i}"), found);
            }
        }
        _ => {}
    }
}

/// Writes a field into one object after the other of a request that is plain without it: one of
/// no list, and those in which anything may stand elsewhere.
#[test]
fn a_field_that_its_place_does_not_list_is_unjudged_wherever_it_is_sent() {
    let generate = json!({ "sampling_params": { "temperature": 0 } });
    let values = [
        json!(1),
        json!(true),
        json!([]),
        json!({ "authorization": "t" }),
    ];
    for (kind, body, at_least) in [
        ("messages", agents_messages_request(), 8),
        ("chat", agents_chat_request(), 4),
        ("completion", passed_on_request(), 40),
        ("generate", text_request("generate", &generate), 1),
    ] {
        let plain = judged(kind, &body).map(|(answer, _)| answer);
        assert_eq!(plain, Some(SecondSend::Harmless), "{kind}");
        let mut places = Vec::new();
        objects(&body, "", &mut places);
        let mut sent_in = std::collections::BTreeSet::new();
        for at in &places {
            for name in ["x_new", "input", "input_schema", "parameters", "schema"] {
                let place = body.pointer(at).unwrap();
                for value in values.iter().filter(|_| place.get(name).is_none()) {
                    let mut written = body.clone();
                    written.pointer_mut(at).unwrap()[name] = value.clone();
                    let Some((answer, sent)) = judged(kind, &written) else {
                        continue;
                    };
                    // A type that does not know the field may leave it out.
                    if sent
                        .pointer(at)
                        .is_some_and(|own| own.get(name) == Some(value))
                    {
                        assert_eq!(answer, SecondSend::Unjudged, "{kind}: `{name}` in `{at}`");
                        sent_in.insert(at);
                    }
                }
            }
        }
        assert!(
            sent_in.len() >= at_least,
            "{kind}: sent in {sent_in:?} alone of {places:?}"
        );
    }
}

/// Takes the kind of one object after the other away, or writes another one.
#[test]
fn an_object_whose_kind_is_missing_or_another_is_unjudged() {
    let body = passed_on_request();
    let mut places = Vec::new();
    objects(&body, "", &mut places);
    let mut tried = 0;
    for at in &places {
        let Some(kind) = body.pointer(at).unwrap().get("type") else {
            continue;
        };
        tried += 1;
        for other in [
            Some(json!([kind])),
            Some(json!([])),
            Some(json!("web_search")),
            Some(json!(1)),
            Some(json!(null)),
            None,
        ] {
            // The kinds that their API lets a client leave out.
            if (kind == "custom" || at == "/thinking") && other.as_ref().is_none_or(Value::is_null)
            {
                continue;
            }
            let mut written = body.clone();
            let place = written.pointer_mut(at).unwrap().as_object_mut().unwrap();
            match &other {
                Some(other) => drop(place.insert("type".to_owned(), other.clone())),
                None => drop(place.remove("type")),
            }
            let answer = judged("completion", &written).map(|(answer, _)| answer);
            assert_eq!(
                answer,
                Some(SecondSend::Unjudged),
                "`{at}` with the type {other:?}"
            );
        }
    }
    assert!(tried >= 15, "{tried} objects with a kind");
}

/// The five values that are not looked at, each in its own place and in one beside it.
#[test]
fn a_value_that_is_not_looked_at_is_plain_in_its_own_place_alone() {
    let open = json!({ "authorization": "t", "any": [{ "url": "https://files.example" }] });
    let turn = |part: Value| json!({ "messages": [{ "role": "user", "content": [part] }] });
    let tool = |tool: Value| json!({ "tools": [tool] });
    let answer = |format: Value| json!({ "response_format": format });
    let call = json!({ "type": "tool_use", "id": "t", "name": "f", "input": open });
    let result = json!({ "type": "tool_result", "tool_use_id": "t", "input": open });
    let pairs = [
        (turn(call), turn(result)),
        (
            tool(json!({ "name": "f", "input_schema": open })),
            tool(json!({ "name": "f", "schema": open })),
        ),
        (
            tool(json!({ "type": "function", "function": { "name": "f", "parameters": open } })),
            tool(json!({ "type": "function", "function": { "name": "f" }, "parameters": open })),
        ),
        (
            answer(
                json!({ "type": "json_schema", "json_schema": { "name": "a", "schema": open } }),
            ),
            answer(json!({ "type": "json_schema", "schema": open })),
        ),
        (
            json!({ "output_config": { "format": { "type": "json_schema", "schema": open } } }),
            json!({ "output_config": { "schema": open } }),
        ),
    ];
    // A completions request passes all of it on as it was written.
    for (own, beside) in pairs {
        assert_second_sends(SecondSend::Harmless, [("completion", own)]);
        assert_second_sends(SecondSend::Unjudged, [("completion", beside)]);
    }
}

#[test]
fn a_shape_of_one_place_is_unjudged_in_another() {
    let turn = |part: Value| json!({ "messages": [{ "role": "user", "content": [part] }] });
    let free = json!({ "authorization": "t" });
    assert_second_sends(
        SecondSend::Unjudged,
        [
            ("chat", turn(json!({ "input": free }))),
            ("chat", turn(json!({ "type": ["tool_use"], "input": free }))),
            (
                "completion",
                turn(json!({ "type": "text", "text": "x", "input": free })),
            ),
            (
                "completion",
                json!({ "tool_choice": { "type": "web_search" } }),
            ),
            (
                "completion",
                json!({ "tool_choice": { "type": "mcp", "name": "mail" } }),
            ),
            ("completion", json!({ "tool_choice": "web_search" })),
            ("completion", json!({ "tool_choice": ["auto"] })),
            (
                "completion",
                json!({ "tool_choice": { "type": "function",
                "function": { "name": "f", "parameters": free } } }),
            ),
            ("messages", json!({ "output_config": { "schema": free } })),
            (
                "completion",
                json!({ "response_format": { "type": "text", "schema": free } }),
            ),
            (
                "completion",
                json!({ "sampling_params": { "messages": [] } }),
            ),
            (
                "completion",
                json!({ "chat_template_kwargs": { "authorization": "t" } }),
            ),
            ("completion", json!({ "background": [] })),
            ("completion", json!({ "background": "off" })),
            ("completion", json!({ "tool_choice": "" })),
            ("completion", turn(json!({ "type": "", "input": free }))),
            ("chat", json!({ "background": [false] })),
            ("chat", turn(json!({ "type": ["text"], "text": "q" }))),
            ("completion", json!({ "background": [false] })),
            ("completion", json!({ "background": true })),
        ],
    );
}

/// Each typed field alone, with an ordinary value. One that is added later is not on the list, so
/// it is `Unjudged` until somebody writes it into the table and here.
#[test]
fn a_typed_field_is_unjudged_until_it_is_listed() {
    fn fields<T: schemars::JsonSchema>() -> Vec<String> {
        let schema = serde_json::to_value(schemars::schema_for!(T)).unwrap();
        schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect()
    }
    let shaped = agents_messages_request();
    let shaped_chat = agents_chat_request();
    let anything = [
        json!(true),
        json!(false),
        json!(1),
        json!("a"),
        json!(["a"]),
        json!([1]),
        json!({ "a": "b" }),
        json!({ "a": 1 }),
        json!({ "type": "enabled" }),
        json!({ "type": "create" }),
        json!([{ "name": "a" }]),
        json!([{ "name": "a", "type": "url", "url": "https://a.example" }]),
        json!({ "type": "json_schema", "schema": {} }),
        json!({ "user_id": "u" }),
        json!({ "effort": "low" }),
        json!({ "include_usage": true }),
        json!({ "temperature": 0 }),
        json!("auto"),
        json!({ "name": "a" }),
    ];
    for (kind, fields, plain) in [
        ("messages", fields::<CreateMessageRequest>(), "max_tokens messages metadata model \
            output_config rid stop_sequences stream system temperature \
            thinking tool_choice tools top_k top_p"),
        ("chat", fields::<ChatCompletionRequest>(), "chat_template_kwargs frequency_penalty \
            ignore_eos logprobs max_completion_tokens max_tokens messages metadata min_p min_tokens \
            model n parallel_tool_calls presence_penalty prompt_cache_key reasoning_effort \
            repetition_penalty response_format rid seed skip_special_tokens stop stop_token_ids \
            stream stream_options temperature thinking tool_choice tools top_k top_logprobs top_p"),
        ("completion", fields::<CompletionRequest>(), "echo frequency_penalty ignore_eos logprobs \
            max_tokens min_p min_tokens model n presence_penalty prompt repetition_penalty rid seed \
            skip_special_tokens stop stop_token_ids stream stream_options suffix temperature top_k \
            top_p user"),
        ("generate", fields::<GenerateRequest>(), "extra_key input_ids log_metrics model no_logs \
            priority return_bytes return_entropy return_logprob return_text_in_logprobs rid \
            sampling_params stream text top_logprobs_num"),
    ] {
        let (mut harmless, mut untried) = (Vec::new(), Vec::new());
        for name in fields {
            // An ordinary value is one that the type takes and that is sent.
            let own = [shaped.get(&name), shaped_chat.get(&name)].into_iter().flatten();
            let mut answers = own.chain(&anything).filter_map(|value| {
                let (answer, sent) = judged(kind, &text_request(kind, &json!({ &name: value })))?;
                (!sent[&name].is_null()).then_some(answer)
            });
            match answers.next() {
                Some(SecondSend::Harmless) => harmless.push(name),
                Some(_) => {}
                None => untried.push(name),
            }
        }
        assert!(untried.is_empty(), "{kind}: write an ordinary value for {untried:?}");
        harmless.sort();
        assert_eq!(harmless.join(" "), plain, "{kind}");
    }
}

#[test]
fn a_credential_in_a_map_inside_the_request_is_unjudged() {
    let tools = json!([{ "type": "mcp", "server_label": "mail", "server_url": "https://mcp.example",
        "authorization": "t" }]);
    assert_second_sends(
        SecondSend::Unjudged,
        [
            (
                "generate",
                json!({ "sampling_params": { "custom_params": { "tools": tools } } }),
            ),
            (
                "chat",
                json!({ "stream": true, "stream_options": { "tools": tools } }),
            ),
            (
                "completion",
                json!({ "stream": true, "stream_options": { "tools": tools } }),
            ),
            ("messages", json!({ "output_config": { "tools": tools } })),
            ("completion", json!({ "tools": tools })),
            ("generate", json!({ "tools": tools })),
        ],
    );
}

#[test]
fn a_member_without_a_kind_that_holds_a_number_or_a_flag_is_unjudged() {
    let turn = |part: Value| json!({ "messages": [{ "role": "user", "content": [part] }] });
    assert_second_sends(
        SecondSend::Unjudged,
        [
            (
                "embedding",
                json!({ "input": [{ "text": "q", "store": true }] }),
            ),
            (
                "classify",
                json!({ "input": [{ "text": "q", "store": 1 }] }),
            ),
            ("chat", turn(json!({ "text": "q", "store": true }))),
            ("chat", turn(json!({ "text": "q", "store": 1 }))),
        ],
    );
}

#[test]
fn a_tool_of_the_kind_of_a_block_is_unjudged() {
    let kinds = [
        "tool_use",
        "tool_result",
        "text",
        "thinking",
        "function",
        "mcp_toolset",
    ];
    let rows = kinds.map(|kind| {
        (
            "messages",
            json!({ "tools": [{ "type": kind, "name": "lookup" }] }),
        )
    });
    assert_second_sends(SecondSend::Unjudged, rows);
}

#[test]
fn an_image_is_harmless_where_the_body_holds_all_of_them() {
    let picture = |url: &str| json!({ "type": "image_url", "image_url": { "url": url } });
    let turn = |parts: Value| json!({ "messages": [{ "role": "user", "content": parts }] });
    let (held, remote) = ("data:image/png;base64,AA==", "https://files.example/a");
    let source = json!({ "type": "url", "url": held });
    let both_held = [
        (
            "messages",
            turn(json!([{ "type": "image", "source": source }])),
        ),
        (
            "chat",
            turn(json!([picture(held), picture("DATA:image;base64,AA==")])),
        ),
    ];
    assert_second_sends(SecondSend::Harmless, both_held);
    let source = |kind: &str| json!([{ "type": "image", "source": { "type": "base64", "media_type": kind, "data": "AA==" } }]);
    let not_held = [
        ("chat", turn(json!([picture(held), picture(remote)]))),
        ("chat", turn(json!([picture("data:video/mp4;base64,AA==")]))),
        ("messages", turn(source("application/pdf"))),
        ("generate", json!({ "image_data": held })),
        (
            "chat",
            turn(json!([{ "type": "image", "source": { "type": "url", "url": [] } }])),
        ),
    ];
    assert_second_sends(SecondSend::Unjudged, not_held);
}

#[test]
fn everything_else_is_unjudged() {
    let turn = |part: Value| json!({ "messages": [{ "role": "user", "content": [part] }] });
    let image = |source: Value| turn(json!({ "type": "image", "source": source }));
    let picture = |url: &str| turn(json!({ "type": "image_url", "image_url": { "url": url } }));
    let tools = |tool: Value| json!({ "tools": [{ "name": "f", "input_schema": { "type": "object" } }, tool] });
    let remote = json!({ "type": "url", "url": "https://files.example/a?signature=s" });
    let none = json!({});
    assert_second_sends(
        SecondSend::Unjudged,
        [
            // Kinds of requests that nobody judged.
            ("embedding", none.clone()),
            ("classify", none.clone()),
            ("rerank", none.clone()),
            ("responses", none.clone()),
            ("count tokens", none),
            // An image that the body does not hold, and any other media.
            ("messages", image(remote.clone())),
            (
                "messages",
                image(json!({ "type": "file", "file_id": "file_1" })),
            ),
            (
                "messages",
                turn(json!({ "type": "document", "source": remote.clone() })),
            ),
            (
                "messages",
                turn(json!({ "type": "document", "source": { "type": "text",
                "media_type": "text/plain", "data": "x" } })),
            ),
            (
                "messages",
                turn(json!({ "type": "tool_result", "tool_use_id": "t",
                "content": [{ "type": "image", "source": remote }] })),
            ),
            ("chat", picture("https://files.example/a?signature=s")),
            ("chat", picture("file:///data/a.png")),
            (
                "chat",
                turn(
                    json!({ "type": "video_url", "video_url": { "url": "data:video/mp4;base64,AA==" } }),
                ),
            ),
            (
                "chat",
                turn(
                    json!({ "type": "input_audio", "input_audio": { "data": "AA==", "format": "wav" } }),
                ),
            ),
            (
                "chat",
                turn(json!({ "type": "file", "file": { "file_id": "file_1" } })),
            ),
            (
                "generate",
                json!({ "image_data": "https://files.example/a" }),
            ),
            (
                "generate",
                json!({ "audio_data": ["data:audio/wav;base64,AA=="] }),
            ),
            // Tools that the server runs, or that somebody else describes.
            (
                "messages",
                tools(json!({ "type": "web_search_20250305", "name": "web_search" })),
            ),
            (
                "messages",
                tools(json!({ "type": "bash_20250124", "name": "bash" })),
            ),
            (
                "messages",
                tools(json!({ "type": "mcp_toolset", "mcp_server_name": "mail" })),
            ),
            (
                "messages",
                tools(
                    json!({ "name": "g", "input_schema": { "type": "object" }, "defer_loading": true }),
                ),
            ),
            (
                "messages",
                turn(
                    json!({ "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
                "input": {} }),
                ),
            ),
            (
                "messages",
                json!({ "mcp_servers": [{ "type": "url", "name": "mail",
                "url": "https://mcp.example", "authorization_token": "t" }] }),
            ),
            ("messages", json!({ "container": "container_1" })),
            (
                "messages",
                json!({ "context_management": { "edits": [{ "type": "compact_20260112" }] } }),
            ),
            (
                "chat",
                json!({ "tools": [{ "type": "builtin_function", "function": { "name": "f" } }] }),
            ),
            (
                "chat",
                json!({ "messages": [{ "role": "system", "content": "x",
                "tools": [{ "type": "function", "function": { "name": "f" } }] }] }),
            ),
            (
                "chat",
                json!({ "tool_choice": { "type": "allowed_tools", "mode": "auto",
                "tools": [{ "type": "mcp", "server_label": "mail" }] } }),
            ),
            ("chat", json!({ "web_search_options": {} })),
            ("completion", json!({ "tools": "https://mcp.example" })),
            ("completion", json!({ "tools": ["web_search"] })),
            // What one server holds, or an engine hands to another.
            (
                "messages",
                json!({ "thread": { "type": "continue", "previous_message_id": "msg_1" } }),
            ),
            ("messages", json!({ "thread": { "type": "create" } })),
            (
                "chat",
                json!({ "messages": [{ "role": "assistant", "content": null, "audio": { "id": "audio_1" } }] }),
            ),
            ("chat", json!({ "session_params": { "id": "s" } })),
            ("chat", json!({ "lora_path": "adapter" })),
            (
                "chat",
                json!({ "kv_transfer_params": { "remote_host": "10.0.0.1" } }),
            ),
            ("chat", json!({ "store": true })),
            ("generate", json!({ "background": true })),
            ("generate", json!({ "conversation_id": "c" })),
            (
                "generate",
                json!({ "bootstrap_host": "10.0.0.1", "bootstrap_room": 7 }),
            ),
            ("generate", json!({ "custom_logit_processor": "code" })),
            // Fields that keep whatever the client wrote.
            (
                "chat",
                json!({ "response_format": { "type": "structural_tag",
 "format": { "type": "triggered_tags", "triggers": ["<f="], "tags": [] } } }),
            ),
            (
                "chat",
                json!({ "chat_template_kwargs": { "documents": [{ "url": "https://files.example" }] } }),
            ),
            (
                "messages",
                json!({ "thinking": { "type": "between_tools", "x_new": 1 } }),
            ),
        ],
    );

    let escaped = r#"{ "model": "m", "max_tokens": 8, "messages": [], "mcp_\u0073ervers":
        [{ "name": "mail", "url": "https://mcp.example" }] }"#;
    let request: CreateMessageRequest = serde_json::from_str(escaped).unwrap();
    assert_eq!(request.second_send(), SecondSend::Unjudged);
}
