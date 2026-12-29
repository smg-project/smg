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

/// What a second send would do of the smallest request of `kind` with `more` written over it.
#[expect(clippy::expect_used, reason = "test helper")]
fn second_send(kind: &str, more: &Value) -> SecondSend {
    fn asked<T: DeserializeOwned + GenerationRequest>(body: Value) -> SecondSend {
        let request: T = serde_json::from_value(body).expect("a request");
        request.second_send()
    }
    let words = "\"mcp_servers\": [{ \"url\": \"https://mcp.example\" }]";
    let turns = json!([{ "role": "user", "content": words }]);
    let (mut body, judge): (Value, fn(Value) -> SecondSend) = match kind {
        "messages" => (
            json!({ "max_tokens": 8, "messages": turns }),
            asked::<CreateMessageRequest>,
        ),
        "chat" => (json!({ "messages": turns }), asked::<ChatCompletionRequest>),
        "completion" => (json!({ "prompt": words }), asked::<CompletionRequest>),
        "generate" => (json!({ "text": words }), asked::<GenerateRequest>),
        "embedding" => (json!({ "input": words }), asked::<EmbeddingRequest>),
        "classify" => (json!({ "input": words }), asked::<ClassifyRequest>),
        "rerank" => (
            json!({ "query": words, "documents": [words] }),
            asked::<RerankRequest>,
        ),
        "responses" => (json!({ "input": words }), asked::<ResponsesRequest>),
        _ => (
            json!({ "messages": turns }),
            asked::<CountMessageTokensRequest>,
        ),
    };
    let fields = body.as_object_mut().expect("an object");
    fields.insert("model".to_owned(), json!("m"));
    fields.extend(more.as_object().expect("an object").clone());
    judge(body)
}

const JUDGED: [&str; 7] = [
    "messages",
    "chat",
    "completion",
    "generate",
    "embedding",
    "classify",
    "rerank",
];
const REMOTE: &str = "https://files.example/a?signature=s";
const HELD: &str = "data:image/png;base64,AA==";

fn assert_second_sends(rows: impl IntoIterator<Item = (&'static str, Value, SecondSend)>) {
    let answered = rows.into_iter().map(|(kind, more, answer)| {
        let given = second_send(kind, &more);
        (given != answer).then(|| format!("{kind}: {more}: {given:?}, not {answer:?}"))
    });
    let wrong: Vec<_> = answered.flatten().collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A request of each kind that carries nothing but text is harmless, also where the text holds the
/// name of a field and an address. A kind that nobody judged says so.
#[test]
fn a_request_of_text_is_harmless_and_an_unjudged_kind_says_so() {
    let none = json!({});
    for kind in JUDGED {
        assert_eq!(second_send(kind, &none), SecondSend::Harmless, "{kind}");
    }
    for kind in ["responses", "count tokens"] {
        assert_eq!(second_send(kind, &none), SecondSend::Unjudged, "{kind}");
    }
}

/// Rerank drops a field that it does not know, so it sends none.
#[test]
fn a_field_that_the_type_does_not_know_is_harmless_by_its_name_alone() {
    use SecondSend::{Harmless, ReachesOut, Unjudged};
    let function = json!({ "type": "function", "function": { "name": "f", "parameters": {} } });
    let mcp = json!({ "type": "mcp", "server_label": "mail", "server_url": "https://mcp.example",
        "authorization": "t" });
    for kind in JUDGED.into_iter().filter(|kind| *kind != "rerank") {
        assert_second_sends(
            [
                (
                    json!({ "cache_salt": "a", "priority": 2, "user": "u" }),
                    Harmless,
                ),
                (
                    json!({ "do_sample": true, "tool_stream": true, "extra_key": "k" }),
                    Harmless,
                ),
                (
                    json!({ "x_new": null, "web_search_options": null }),
                    Harmless,
                ),
                (json!({ "x_new": 1 }), Unjudged),
                (json!({ "store": true }), Unjudged),
                (json!({ "webhook_url": "https://hooks.example" }), Unjudged),
                (json!({ "documents_from": ["file-1"] }), Unjudged),
                (
                    json!({ "mcp_servers": [{ "name": "mail", "url": "https://mcp.example",
                    "authorization_token": "t" }] }),
                    ReachesOut,
                ),
                (json!({ "container": "container_1" }), ReachesOut),
                (json!({ "web_search_options": {} }), ReachesOut),
                (
                    json!({ "kv_transfer_params": { "remote_host": "10.0.0.1" } }),
                    ReachesOut,
                ),
                (
                    json!({ "ec_transfer_params": { "peer": "10.0.0.1" } }),
                    ReachesOut,
                ),
                (json!({ "bootstrap_host": "10.0.0.1" }), ReachesOut),
                (json!({ "bootstrap_port": 1, "x_new": 1 }), ReachesOut),
                (json!({ "bootstrap_room": 7 }), ReachesOut),
            ]
            .map(|(more, answer)| (kind, more, answer)),
        );
    }
    for kind in ["completion", "generate", "embedding", "classify"] {
        assert_second_sends([
            (kind, json!({ "tools": [function] }), Harmless),
            (kind, json!({ "tools": [function, mcp] }), ReachesOut),
            (kind, json!({ "tools": [] }), Harmless),
        ]);
        assert_second_sends(
            [
                json!({ "tools": "https://mcp.example" }),
                json!({ "tools": ["web_search"] }),
                json!({ "tools": [{ "name": "f", "server_url": "https://mcp.example" }] }),
                json!({ "tools": [{ "name": "f", "authorization": "t" }] }),
                json!({ "tools": [{ "type": 5, "name": "f" }] }),
                json!({ "tools": [{ "type": "function", "function": { "name": "f", "url": "x" } }] }),
            ]
            .map(|more| (kind, more, Unjudged)),
        );
    }
}

/// The names that one server holds, or fetches by, in the typed fields of each kind.
#[test]
fn a_file_a_store_or_an_id_that_another_server_holds_is_not_harmless() {
    use SecondSend::{Harmless, ReachesOut, Unjudged};
    let turn = |part: Value| json!({ "messages": [{ "role": "user", "content": [part] }] });
    let image = |source: Value| turn(json!({ "type": "image", "source": source }));
    let document = |source: Value| turn(json!({ "type": "document", "source": source }));
    let result =
        |part: Value| turn(json!({ "type": "tool_result", "tool_use_id": "t", "content": [part] }));
    let base64 = json!({ "type": "base64", "media_type": "image/png", "data": "AA==" });
    let remote = json!({ "type": "url", "url": REMOTE });
    let file = json!({ "type": "file", "file_id": "file_1" });
    assert_second_sends([
        (
            "messages",
            json!({ "thinking": { "type": "enabled", "budget_tokens": 1024 } }),
            Harmless,
        ),
        (
            "messages",
            json!({ "thinking": { "type": "between_tools", "x_new": "y" } }),
            Unjudged,
        ),
        (
            "chat",
            json!({ "response_format": { "type": "json_schema", "json_schema": { "name": "a",
            "schema": { "type": "object" } } } }),
            Harmless,
        ),
        (
            "chat",
            json!({ "response_format": { "type": "structural_tag", "x_new": "y" } }),
            Unjudged,
        ),
        ("messages", image(base64.clone()), Harmless),
        (
            "messages",
            image(json!({ "type": "url", "url": HELD })),
            Harmless,
        ),
        ("messages", image(remote.clone()), ReachesOut),
        ("messages", image(file.clone()), Unjudged),
        (
            "messages",
            document(json!({ "type": "text", "data": REMOTE })),
            Harmless,
        ),
        ("messages", document(remote.clone()), ReachesOut),
        ("messages", document(file), Unjudged),
        (
            "messages",
            document(json!({ "type": "content",
            "content": [{ "type": "image", "source": remote }] })),
            ReachesOut,
        ),
        (
            "messages",
            result(json!({ "type": "text", "text": REMOTE })),
            Harmless,
        ),
        (
            "messages",
            result(json!({ "type": "image", "source": base64 })),
            Harmless,
        ),
        (
            "messages",
            result(json!({ "type": "image", "source": remote })),
            ReachesOut,
        ),
        (
            "messages",
            turn(
                json!({ "type": "search_result", "source": REMOTE, "title": "t",
            "content": [{ "type": "text", "text": "x" }] }),
            ),
            Harmless,
        ),
        (
            "messages",
            turn(json!({ "type": "container_upload", "file_id": "file_1" })),
            Unjudged,
        ),
        (
            "messages",
            turn(json!({ "type": "server_tool_use", "id": "srvtoolu_1",
            "name": "web_search", "input": {} })),
            Unjudged,
        ),
        (
            "messages",
            turn(json!({ "type": "tool_use", "id": "toolu_1", "name": "f",
            "input": { "url": REMOTE } })),
            Harmless,
        ),
        (
            "messages",
            turn(json!({ "type": "thinking", "thinking": "x", "signature": "s" })),
            Harmless,
        ),
        (
            "messages",
            json!({ "thread": { "type": "continue", "previous_message_id": "msg_1" } }),
            Unjudged,
        ),
        (
            "messages",
            json!({ "thread": { "type": "create" } }),
            Unjudged,
        ),
        (
            "messages",
            json!({ "output_config": { "effort": "high" } }),
            Harmless,
        ),
        (
            "messages",
            json!({ "output_config": { "x_new": "y" } }),
            Unjudged,
        ),
        (
            "chat",
            turn(json!({ "type": "image_url", "image_url": { "url": HELD, "detail": "low" } })),
            Harmless,
        ),
        (
            "chat",
            turn(json!({ "type": "image_url", "image_url": { "url": REMOTE } })),
            ReachesOut,
        ),
        (
            "chat",
            turn(json!({ "type": "image_url", "image_url": { "url": "HTTPS://files.example/a" } })),
            ReachesOut,
        ),
        (
            "chat",
            turn(json!({ "type": "image_url", "image_url": { "url": "/srv/a.png" } })),
            Unjudged,
        ),
        (
            "chat",
            turn(json!({ "type": "audio_url", "audio_url": { "url": REMOTE } })),
            ReachesOut,
        ),
        (
            "chat",
            turn(json!({ "type": "video_url", "video_url": { "url": REMOTE } })),
            ReachesOut,
        ),
        (
            "chat",
            turn(
                json!({ "type": "input_audio", "input_audio": { "data": "AA==", "format": "wav" } }),
            ),
            Harmless,
        ),
        (
            "chat",
            turn(json!({ "type": "file", "file": { "file_id": "file_1" } })),
            Unjudged,
        ),
        (
            "chat",
            turn(json!({ "type": "image", "id": "file_1" })),
            Unjudged,
        ),
        (
            "chat",
            turn(json!({ "type": "image", "source": REMOTE })),
            Unjudged,
        ),
        ("chat", turn(json!({ "image": REMOTE })), ReachesOut),
        (
            "chat",
            json!({ "messages": [{ "role": "assistant", "content": null,
            "audio": { "id": "audio_1" } }] }),
            Unjudged,
        ),
        (
            "chat",
            json!({ "messages": [{ "role": "assistant", "content": null, "tool_calls": [
            { "id": "call_1", "type": "function", "function": { "name": "f", "arguments": "{}" } }] },
            { "role": "tool", "tool_call_id": "call_1", "content": "x" }] }),
            Harmless,
        ),
        (
            "chat",
            json!({ "messages": [{ "role": "system", "content": "x",
            "tools": [{ "type": "builtin_function", "function": { "name": "$web_search" } }] }] }),
            ReachesOut,
        ),
        (
            "chat",
            json!({ "stream": true, "stream_options": { "include_usage": true } }),
            Harmless,
        ),
        (
            "chat",
            json!({ "stream": true, "stream_options": { "x_new": "y" } }),
            Unjudged,
        ),
        ("chat", json!({ "session_params": { "id": "s" } }), Unjudged),
        ("chat", json!({ "lora_path": "adapter" }), Unjudged),
        (
            "completion",
            json!({ "session_params": { "id": "s" } }),
            Unjudged,
        ),
        ("completion", json!({ "lora_path": "adapter" }), Unjudged),
        (
            "completion",
            json!({ "stream": true, "stream_options": { "x_new": "y" } }),
            Unjudged,
        ),
        ("generate", json!({ "image_data": REMOTE }), ReachesOut),
        (
            "generate",
            json!({ "image_data": [[HELD, { "url": REMOTE }]] }),
            ReachesOut,
        ),
        ("generate", json!({ "image_data": [HELD] }), Harmless),
        ("generate", json!({ "image_data": "a.png" }), Unjudged),
        ("generate", json!({ "video_data": [REMOTE] }), ReachesOut),
        ("generate", json!({ "audio_data": REMOTE }), ReachesOut),
        (
            "generate",
            json!({ "text": null, "input_embeds": [[0.5, 1.0]] }),
            Harmless,
        ),
        (
            "generate",
            json!({ "session_params": { "id": "s" } }),
            Unjudged,
        ),
        ("generate", json!({ "conversation_id": "c" }), Unjudged),
        ("generate", json!({ "background": true }), Unjudged),
        ("generate", json!({ "background": false }), Harmless),
        ("generate", json!({ "lora_path": "adapter" }), Unjudged),
        ("generate", json!({ "lora_id": "a1" }), Unjudged),
        (
            "generate",
            json!({ "custom_logit_processor": "code" }),
            Unjudged,
        ),
        (
            "generate",
            json!({ "sampling_params": { "regex": "a+" } }),
            Harmless,
        ),
        (
            "generate",
            json!({ "sampling_params": { "custom_params": { "x_new": 1 } } }),
            Unjudged,
        ),
        (
            "embedding",
            json!({ "input": [{ "text": REMOTE }, { "image": HELD }] }),
            Harmless,
        ),
        (
            "embedding",
            json!({ "input": [{ "text": "a" }, { "image": REMOTE }] }),
            ReachesOut,
        ),
        (
            "embedding",
            json!({ "input": [{ "id": "file_1" }] }),
            Unjudged,
        ),
        ("embedding", json!({ "input": [[1, 2], [3]] }), Harmless),
        (
            "classify",
            json!({ "input": [{ "video": REMOTE }] }),
            ReachesOut,
        ),
    ]);
}

#[test]
fn a_tool_that_the_server_runs_reaches_out() {
    use SecondSend::{Harmless, ReachesOut, Unjudged};
    let schema = json!({ "type": "object" });
    let tools = |tool: Value| json!({ "tools": [{ "name": "f", "input_schema": schema }, tool] });
    assert_second_sends([
        (
            "messages",
            json!({ "mcp_servers": [], "tools": [] }),
            Harmless,
        ),
        (
            "messages",
            tools(json!({ "name": "g", "input_schema": schema, "defer_loading": true })),
            Harmless,
        ),
        (
            "messages",
            tools(json!({ "type": "custom", "name": "g", "input_schema": schema })),
            Harmless,
        ),
        (
            "messages",
            tools(json!({ "name": "g", "input_schema": schema, "x_new": "y" })),
            Unjudged,
        ),
        (
            "messages",
            tools(json!({ "type": "web_search_20250305", "name": "web_search" })),
            ReachesOut,
        ),
        (
            "messages",
            tools(json!({ "type": "web_fetch_20250910", "name": "web_fetch",
            "input_schema": schema })),
            ReachesOut,
        ),
        (
            "messages",
            tools(json!({ "type": "mcp_toolset", "mcp_server_name": "mail" })),
            ReachesOut,
        ),
        (
            "chat",
            json!({ "tools": [{ "type": "builtin_function", "function": { "name": "f" } }] }),
            ReachesOut,
        ),
        (
            "chat",
            json!({ "tools": [{ "type": "function", "function": { "name": "f",
            "x_new": "y" } }] }),
            Unjudged,
        ),
        (
            "chat",
            json!({ "functions": [{ "name": "f", "parameters": schema }] }),
            Harmless,
        ),
    ]);

    let escaped = r#"{ "model": "m", "max_tokens": 8, "messages": [], "mcp_\u0073ervers":
        [{ "name": "mail", "url": "https://mcp.example" }] }"#;
    let request: CreateMessageRequest = serde_json::from_str(escaped).unwrap();
    assert_eq!(request.second_send(), ReachesOut);
}

/// `second_send` calls a typed field harmless where it does not name it. So a new field is judged
/// first, and then written here.
#[test]
fn every_typed_field_is_judged() {
    fn fields<T: schemars::JsonSchema>() -> String {
        let schema = serde_json::to_value(schemars::schema_for!(T)).unwrap();
        let mut names: Vec<_> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        names.sort();
        names.join(" ")
    }
    for (kind, fields, judged) in [
        (
            "messages",
            fields::<CreateMessageRequest>(),
            "container max_tokens mcp_servers messages metadata model output_config \
             output_format rid service_tier stop_sequences stream system temperature \
             thinking thread tool_choice tools top_k top_p",
        ),
        (
            "chat",
            fields::<ChatCompletionRequest>(),
            "add_generation_prompt chat_template_kwargs continue_final_message ebnf \
             frequency_penalty function_call functions ignore_eos logit_bias logprobs \
             lora_path max_completion_tokens max_tokens messages metadata min_p min_tokens \
             modalities model n no_stop_trim parallel_tool_calls presence_penalty \
             prompt_cache_key reasoning_effort regex repetition_penalty response_format \
             return_audio return_hidden_states return_prompt_text rid safety_identifier \
             sampling_seed seed separate_reasoning service_tier session_params \
             skip_special_tokens stop stop_token_ids stream stream_options \
             stream_reasoning temperature thinking tool_choice tools top_k top_logprobs \
             top_p verbosity",
        ),
        (
            "completion",
            fields::<CompletionRequest>(),
            "best_of ebnf echo frequency_penalty ignore_eos json_schema logit_bias \
             logprobs lora_path max_tokens min_p min_tokens model n no_stop_trim \
             presence_penalty prompt regex repetition_penalty return_hidden_states rid \
             sampling_seed seed session_params skip_special_tokens stop stop_token_ids \
             stream stream_options suffix temperature top_k top_p user",
        ),
        (
            "generate",
            fields::<GenerateRequest>(),
            "audio_data background bootstrap_host bootstrap_pair_key bootstrap_port \
             bootstrap_room conversation_id custom_labels custom_logit_processor \
             data_parallel_rank extra_key image_data input_embeds input_ids log_metrics \
             logprob_start_len lora_id lora_path modalities model no_logs priority \
             return_bytes return_entropy return_hidden_states return_logprob \
             return_prompt_token_ids return_text_in_logprobs rid sampling_params \
             session_params stream text token_ids_logprob top_logprobs_num video_data",
        ),
        (
            "embedding",
            fields::<EmbeddingRequest>(),
            "dimensions encoding_format input model rid user",
        ),
        (
            "classify",
            fields::<ClassifyRequest>(),
            "input model priority rid user",
        ),
        (
            "rerank",
            fields::<RerankRequest>(),
            "documents model query return_documents rid top_k user",
        ),
    ] {
        assert_eq!(fields, judged, "{kind}: judge a new field in `second_send`");
    }
}
