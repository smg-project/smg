use std::fmt;

use openai_protocol::interactions::{
    AudioMimeType, Delta, DocumentMimeType, ImageMimeType, InteractionStreamEvent,
    InteractionsError, InteractionsRequest, InteractionsStatus, MediaResolution, VideoMimeType,
};
use serde::{ser, Serialize, Serializer};
use serde_json::json;
use validator::Validate;

/// The `file_search` tool is not supported on Interactions and is refused on
/// `tools` whether sent alone or alongside other tools; `google_search` and a
/// named function pass.
#[test]
fn file_search_tool_is_rejected() {
    for tools in [
        json!([{"type": "file_search"}]),
        json!([
            {"type": "function", "name": "f"},
            {"type": "file_search", "file_search_store_names": ["stores/1"]}
        ]),
    ] {
        let req: InteractionsRequest = serde_json::from_value(json!({
            "model": "gemini-2.5-flash",
            "input": "hi",
            "tools": tools.clone()
        }))
        .expect("a valid Interactions request shape");
        let Err(errors) = req.validate() else {
            panic!("{tools} is accepted");
        };
        let error = &errors.field_errors()["tools"][0];
        assert_eq!(error.code, "file_search_tool_not_supported", "{tools}");
    }

    let valid: InteractionsRequest = serde_json::from_value(json!({
        "model": "gemini-2.5-flash",
        "input": "hi",
        "tools": [{"type": "google_search"}, {"type": "function", "name": "f"}]
    }))
    .expect("a valid Interactions request shape");
    assert!(valid.validate().is_ok());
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

struct EventRec {
    hr: bool,
    out: Vec<String>,
}

impl EventRec {
    fn capture<T: Serialize>(value: &T, hr: bool) -> String {
        let mut rec = Self {
            hr,
            out: Vec::new(),
        };
        assert!(value.serialize(&mut rec).is_ok());
        rec.out.join("|")
    }
}

impl ser::SerializeSeq for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), RecErr> {
        self.out.push("]".into());
        Ok(())
    }
}
impl ser::SerializeTuple for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), RecErr> {
        self.out.push(")".into());
        Ok(())
    }
}
impl ser::SerializeTupleStruct for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), RecErr> {
        self.out.push(")".into());
        Ok(())
    }
}
impl ser::SerializeTupleVariant for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), RecErr> {
        self.out.push(")".into());
        Ok(())
    }
}
impl ser::SerializeMap for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
        self.out.push("mk".into());
        k.serialize(&mut **self)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
        self.out.push("mv".into());
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), RecErr> {
        self.out.push("em".into());
        Ok(())
    }
}
impl ser::SerializeStruct for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        v: &T,
    ) -> Result<(), RecErr> {
        self.out.push(format!("f:{key}"));
        v.serialize(&mut **self)
    }
    fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
        self.out.push(format!("skip:{key}"));
        Ok(())
    }
    fn end(self) -> Result<(), RecErr> {
        self.out.push("es".into());
        Ok(())
    }
}
impl ser::SerializeStructVariant for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        v: &T,
    ) -> Result<(), RecErr> {
        self.out.push(format!("f:{key}"));
        v.serialize(&mut **self)
    }
    fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
        self.out.push(format!("skip:{key}"));
        Ok(())
    }
    fn end(self) -> Result<(), RecErr> {
        self.out.push("esv".into());
        Ok(())
    }
}

impl Serializer for &mut EventRec {
    type Ok = ();
    type Error = RecErr;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn is_human_readable(&self) -> bool {
        self.hr
    }
    fn serialize_bool(self, v: bool) -> Result<(), RecErr> {
        self.out.push(format!("b:{v}"));
        Ok(())
    }
    fn serialize_i8(self, v: i8) -> Result<(), RecErr> {
        self.out.push(format!("i8:{v}"));
        Ok(())
    }
    fn serialize_i16(self, v: i16) -> Result<(), RecErr> {
        self.out.push(format!("i16:{v}"));
        Ok(())
    }
    fn serialize_i32(self, v: i32) -> Result<(), RecErr> {
        self.out.push(format!("i32:{v}"));
        Ok(())
    }
    fn serialize_i64(self, v: i64) -> Result<(), RecErr> {
        self.out.push(format!("i64:{v}"));
        Ok(())
    }
    fn serialize_u8(self, v: u8) -> Result<(), RecErr> {
        self.out.push(format!("u8:{v}"));
        Ok(())
    }
    fn serialize_u16(self, v: u16) -> Result<(), RecErr> {
        self.out.push(format!("u16:{v}"));
        Ok(())
    }
    fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
        self.out.push(format!("u32:{v}"));
        Ok(())
    }
    fn serialize_u64(self, v: u64) -> Result<(), RecErr> {
        self.out.push(format!("u64:{v}"));
        Ok(())
    }
    fn serialize_f32(self, v: f32) -> Result<(), RecErr> {
        self.out.push(format!("f32:{v}"));
        Ok(())
    }
    fn serialize_f64(self, v: f64) -> Result<(), RecErr> {
        self.out.push(format!("f64:{v}"));
        Ok(())
    }
    fn serialize_char(self, v: char) -> Result<(), RecErr> {
        self.out.push(format!("c:{v}"));
        Ok(())
    }
    fn serialize_str(self, v: &str) -> Result<(), RecErr> {
        self.out.push(format!("s:{v:?}"));
        Ok(())
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<(), RecErr> {
        self.out.push(format!("bytes:{}", v.len()));
        Ok(())
    }
    fn serialize_none(self) -> Result<(), RecErr> {
        self.out.push("None".into());
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), RecErr> {
        self.out.push("Some(".into());
        v.serialize(&mut *self)?;
        self.out.push(")".into());
        Ok(())
    }
    fn serialize_unit(self) -> Result<(), RecErr> {
        self.out.push("unit".into());
        Ok(())
    }
    fn serialize_unit_struct(self, n: &'static str) -> Result<(), RecErr> {
        self.out.push(format!("us:{n}"));
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        n: &'static str,
        i: u32,
        v: &'static str,
    ) -> Result<(), RecErr> {
        self.out.push(format!("uv:{n}::{v}#{i}"));
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        n: &'static str,
        v: &T,
    ) -> Result<(), RecErr> {
        self.out.push(format!("nt:{n}"));
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        n: &'static str,
        i: u32,
        var: &'static str,
        v: &T,
    ) -> Result<(), RecErr> {
        self.out.push(format!("ntv:{n}::{var}#{i}"));
        v.serialize(self)
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self, RecErr> {
        self.out.push(format!("seq:{len:?}"));
        Ok(self)
    }
    fn serialize_tuple(self, len: usize) -> Result<Self, RecErr> {
        self.out.push(format!("tup:{len}"));
        Ok(self)
    }
    fn serialize_tuple_struct(self, n: &'static str, len: usize) -> Result<Self, RecErr> {
        self.out.push(format!("ts:{n}:{len}"));
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        n: &'static str,
        i: u32,
        v: &'static str,
        len: usize,
    ) -> Result<Self, RecErr> {
        self.out.push(format!("tv:{n}::{v}#{i}:{len}"));
        Ok(self)
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Self, RecErr> {
        self.out.push(format!("map:{len:?}"));
        Ok(self)
    }
    fn serialize_struct(self, n: &'static str, len: usize) -> Result<Self, RecErr> {
        self.out.push(format!("st:{n}:{len}"));
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        n: &'static str,
        i: u32,
        v: &'static str,
        len: usize,
    ) -> Result<Self, RecErr> {
        self.out.push(format!("sv:{n}::{v}#{i}:{len}"));
        Ok(self)
    }
}

fn assert_canonical_json<T: Serialize + serde::de::DeserializeOwned>(canonical: &str) {
    let val = serde_json::from_str::<T>(canonical);
    assert!(val.is_ok(), "parse canonical `{canonical}` failed");
    let Ok(val) = val else { return };
    assert_eq!(serde_json::to_string(&val).ok().as_deref(), Some(canonical));
    let mut buf = Vec::new();
    assert!(serde_json::to_writer(&mut buf, &val).is_ok());
    assert_eq!(String::from_utf8(buf).ok().as_deref(), Some(canonical));
    let pretty = serde_json::to_string_pretty(&val);
    assert!(pretty.is_ok(), "to_string_pretty failed");
    let Ok(pretty) = pretty else { return };
    let from_pretty = serde_json::from_str::<T>(&pretty);
    assert!(from_pretty.is_ok(), "reparse pretty failed");
    let Ok(from_pretty) = from_pretty else { return };
    assert_eq!(
        serde_json::to_string(&from_pretty).ok().as_deref(),
        Some(canonical)
    );
    let expected_val = serde_json::from_str::<serde_json::Value>(canonical);
    assert!(expected_val.is_ok());
    assert_eq!(serde_json::to_value(&val).ok(), expected_val.ok());
}

#[test]
fn interactions_stream_event_delta_and_error_direct_serialize_parity() {
    for err_json in [
        "{}",
        r#"{"code":"invalid_request"}"#,
        r#"{"message":"bad input"}"#,
        r#"{"code":"rate_limited","message":"slow down"}"#,
    ] {
        assert_canonical_json::<InteractionsError>(err_json);
    }

    for delta_json in [
        r#"{"type":"text"}"#,
        r#"{"type":"text","text":"Hello","annotations":[{"start_index":0,"end_index":5,"type":"url_citation","url":"https://e","title":"E"}]}"#,
        r#"{"type":"image"}"#,
        r#"{"type":"image","data":"AA==","uri":"https://e/i.png","mime_type":"image/png","resolution":"high"}"#,
        r#"{"type":"audio"}"#,
        r#"{"type":"audio","data":"AA==","uri":"https://e/a.wav","mime_type":"audio/wav","channels":2,"sample_rate":48000}"#,
        r#"{"type":"document"}"#,
        r#"{"type":"document","data":"AA==","uri":"https://e/d.pdf","mime_type":"application/pdf"}"#,
        r#"{"type":"video"}"#,
        r#"{"type":"video","data":"AA==","uri":"https://e/v.mp4","mime_type":"video/mp4","resolution":"ultra_high"}"#,
        r#"{"type":"thought_summary"}"#,
        r#"{"type":"thought_summary","content":{"type":"text","text":"step"}}"#,
        r#"{"type":"thought_signature"}"#,
        r#"{"type":"thought_signature","signature":"sig1"}"#,
        r#"{"type":"function_call"}"#,
        r#"{"type":"function_call","name":"f","arguments":"{}","id":"c1"}"#,
        r#"{"type":"function_result"}"#,
        r#"{"type":"function_result","name":"f","is_error":false,"result":{"ok":true},"call_id":"c1"}"#,
        r#"{"type":"code_execution_call"}"#,
        r#"{"type":"code_execution_call","arguments":{"language":"python","code":"1+1"},"id":"ce1"}"#,
        r#"{"type":"code_execution_result"}"#,
        r#"{"type":"code_execution_result","result":"2","is_error":false,"signature":"s","call_id":"ce1"}"#,
        r#"{"type":"url_context_call"}"#,
        r#"{"type":"url_context_call","arguments":{"urls":["https://e"]},"id":"uc1"}"#,
        r#"{"type":"url_context_result"}"#,
        r#"{"type":"url_context_result","signature":"s","result":[{"url":"https://e","status":"success"}],"is_error":false,"call_id":"uc1"}"#,
        r#"{"type":"google_search_call"}"#,
        r#"{"type":"google_search_call","arguments":{"queries":["smg"]},"id":"gs1"}"#,
        r#"{"type":"google_search_result"}"#,
        r#"{"type":"google_search_result","signature":"s","result":[{"url":"https://e","title":"T","rendered_content":"R"}],"is_error":false,"call_id":"gs1"}"#,
        r#"{"type":"file_search_call"}"#,
        r#"{"type":"file_search_call","id":"fs1"}"#,
        r#"{"type":"file_search_result"}"#,
        r#"{"type":"file_search_result","result":[{"title":"T","text":"X","file_search_store":"s1"}]}"#,
        r#"{"type":"mcp_server_tool_call"}"#,
        r#"{"type":"mcp_server_tool_call","name":"t","server_name":"srv","arguments":{"a":1},"id":"m1"}"#,
        r#"{"type":"mcp_server_tool_result"}"#,
        r#"{"type":"mcp_server_tool_result","name":"t","server_name":"srv","result":{"b":2},"call_id":"m1"}"#,
    ] {
        assert_canonical_json::<Delta>(delta_json);
    }

    for event_json in [
        r#"{"event_type":"interaction.start"}"#,
        r#"{"event_type":"interaction.start","interaction":{"id":"int_1","status":"in_progress"},"event_id":"e1"}"#,
        r#"{"event_type":"interaction.complete"}"#,
        r#"{"event_type":"interaction.complete","interaction":{"id":"int_1","status":"completed"},"event_id":"e2"}"#,
        r#"{"event_type":"interaction.status_update"}"#,
        r#"{"event_type":"interaction.status_update","interaction_id":"int_1","status":"requires_action","event_id":"e3"}"#,
        r#"{"event_type":"content.start"}"#,
        r#"{"event_type":"content.start","index":0,"content":{"type":"text","text":"hi"},"event_id":"e4"}"#,
        r#"{"event_type":"content.delta"}"#,
        r#"{"event_type":"content.delta","index":0,"delta":{"type":"text","text":"Hello"}}"#,
        r#"{"event_type":"content.delta","index":0,"event_id":"e5","delta":{"type":"text","text":"Hello","annotations":[{"type":"url_citation","url":"https://e"}]}}"#,
        r#"{"event_type":"content.stop"}"#,
        r#"{"event_type":"content.stop","index":0,"event_id":"e6"}"#,
        r#"{"event_type":"error"}"#,
        r#"{"event_type":"error","error":{"code":"internal","message":"boom"},"event_id":"e7"}"#,
    ] {
        assert_canonical_json::<InteractionStreamEvent>(event_json);
    }

    let hot = InteractionStreamEvent::ContentDelta {
        index: Some(0),
        event_id: None,
        delta: Some(Delta::Text {
            text: Some("Hello".into()),
            annotations: None,
        }),
    };
    let expected_hot = r#"st:InteractionStreamEvent:3|f:event_type|s:"content.delta"|f:index|Some(|u32:0|)|skip:event_id|f:delta|Some(|st:Delta:2|f:type|s:"text"|f:text|Some(|s:"Hello"|)|skip:annotations|es|)|es"#;
    for hr in [true, false] {
        assert_eq!(EventRec::capture(&hot, hr), expected_hot);
    }

    let status_ev = InteractionStreamEvent::InteractionStatusUpdate {
        interaction_id: Some("i1".into()),
        status: Some(InteractionsStatus::RequiresAction),
        event_id: None,
    };
    let expected_status = r#"st:InteractionStreamEvent:3|f:event_type|s:"interaction.status_update"|f:interaction_id|Some(|s:"i1"|)|f:status|Some(|uv:InteractionsStatus::requires_action#1|)|skip:event_id|es"#;
    for hr in [true, false] {
        assert_eq!(EventRec::capture(&status_ev, hr), expected_status);
    }

    let media_deltas = [
        (
            Delta::Image {
                data: None,
                uri: None,
                mime_type: Some(ImageMimeType::Webp),
                resolution: Some(MediaResolution::High),
            },
            r#"st:Delta:3|f:type|s:"image"|skip:data|skip:uri|f:mime_type|Some(|uv:ImageMimeType::image/webp#2|)|f:resolution|Some(|uv:MediaResolution::high#2|)|es"#,
        ),
        (
            Delta::Audio {
                data: None,
                uri: None,
                mime_type: Some(AudioMimeType::Flac),
                channels: Some(2),
                sample_rate: None,
            },
            r#"st:Delta:3|f:type|s:"audio"|skip:data|skip:uri|f:mime_type|Some(|uv:AudioMimeType::audio/flac#5|)|f:channels|Some(|u32:2|)|skip:sample_rate|es"#,
        ),
        (
            Delta::Document {
                data: None,
                uri: None,
                mime_type: Some(DocumentMimeType::Pdf),
            },
            r#"st:Delta:2|f:type|s:"document"|skip:data|skip:uri|f:mime_type|Some(|uv:DocumentMimeType::application/pdf#0|)|es"#,
        ),
        (
            Delta::Video {
                data: None,
                uri: None,
                mime_type: Some(VideoMimeType::Webm),
                resolution: Some(MediaResolution::Low),
            },
            r#"st:Delta:3|f:type|s:"video"|skip:data|skip:uri|f:mime_type|Some(|uv:VideoMimeType::video/webm#6|)|f:resolution|Some(|uv:MediaResolution::low#0|)|es"#,
        ),
    ];
    for (delta, expected) in media_deltas {
        for hr in [true, false] {
            assert_eq!(EventRec::capture(&delta, hr), expected);
        }
    }

    let err_only_code = InteractionsError {
        code: Some("e".into()),
        message: None,
    };
    for hr in [true, false] {
        assert_eq!(
            EventRec::capture(&err_only_code, hr),
            r#"st:InteractionsError:1|f:code|Some(|s:"e"|)|skip:message|es"#
        );
    }

    let extra_events = [
        (
            InteractionStreamEvent::ContentDelta {
                index: None,
                event_id: Some("e0".into()),
                delta: Some(Delta::Text {
                    text: None,
                    annotations: None,
                }),
            },
            r#"st:InteractionStreamEvent:3|f:event_type|s:"content.delta"|skip:index|f:event_id|Some(|s:"e0"|)|f:delta|Some(|st:Delta:1|f:type|s:"text"|skip:text|skip:annotations|es|)|es"#,
        ),
        (
            InteractionStreamEvent::ContentDelta {
                index: Some(1),
                event_id: None,
                delta: None,
            },
            r#"st:InteractionStreamEvent:2|f:event_type|s:"content.delta"|f:index|Some(|u32:1|)|skip:event_id|skip:delta|es"#,
        ),
        (
            InteractionStreamEvent::ContentDelta {
                index: Some(0),
                event_id: None,
                delta: Some(Delta::Text {
                    text: Some("hi".into()),
                    annotations: Some(vec![]),
                }),
            },
            r#"st:InteractionStreamEvent:3|f:event_type|s:"content.delta"|f:index|Some(|u32:0|)|skip:event_id|f:delta|Some(|st:Delta:3|f:type|s:"text"|f:text|Some(|s:"hi"|)|f:annotations|Some(|seq:Some(0)|]|)|es|)|es"#,
        ),
        (
            InteractionStreamEvent::ContentDelta {
                index: Some(2),
                event_id: Some("ef".into()),
                delta: Some(Delta::FunctionCall {
                    name: Some("f".into()),
                    arguments: None,
                    id: Some("c1".into()),
                }),
            },
            r#"st:InteractionStreamEvent:4|f:event_type|s:"content.delta"|f:index|Some(|u32:2|)|f:event_id|Some(|s:"ef"|)|f:delta|Some(|st:Delta:3|f:type|s:"function_call"|f:name|Some(|s:"f"|)|skip:arguments|f:id|Some(|s:"c1"|)|es|)|es"#,
        ),
    ];
    for (ev, expected) in extra_events {
        for hr in [true, false] {
            assert_eq!(EventRec::capture(&ev, hr), expected);
        }
    }
}

#[cfg(feature = "axum")]
#[test]
fn interactions_validated_json_direct_fast_path_matches_serde_parity() {
    use std::{
        collections::VecDeque,
        pin::Pin,
        task::{Context, Poll},
    };

    use axum::{
        body::{to_bytes, Body, Bytes},
        extract::FromRequest,
        http::Request,
    };
    use http_body::{Body as HttpBody, Frame};
    use openai_protocol::validated::ValidatedJson;
    use tokio::runtime::Builder;

    struct PendingFrames(VecDeque<Option<Bytes>>);
    impl HttpBody for PendingFrames {
        type Data = Bytes;
        type Error = std::convert::Infallible;
        fn poll_frame(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
            match self.0.pop_front() {
                Some(Some(chunk)) => Poll::Ready(Some(Ok(Frame::data(chunk)))),
                Some(None) => {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
                None => Poll::Ready(None),
            }
        }
    }

    let rt = Builder::new_current_thread().build().unwrap();
    let extract = |body: Body| {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(body)
            .unwrap();
        rt.block_on(ValidatedJson::<InteractionsRequest>::from_request(req, &()))
    };
    let post_two_frame = |raw: &[u8]| {
        let mid = raw.len() / 2;
        Body::new(PendingFrames(VecDeque::from([
            Some(Bytes::copy_from_slice(&raw[..mid])),
            None,
            Some(Bytes::copy_from_slice(&raw[mid..])),
        ])))
    };
    let nested_arr = |d: usize| format!("{}{}", "[".repeat(d), "]".repeat(d));
    let flat_130_items = format!(
        "[{}]",
        (0..130)
            .map(|i| format!(r#"{{"k":"v{i}","n":{i}}}"#))
            .collect::<Vec<_>>()
            .join(",")
    );
    let flat_130_tools = format!(
        "[{}]",
        (0..130)
            .map(|i| format!(
                r#"{{"type":"function","name":"fn_{i}","description":"tool {i}","parameters":{{"type":"object","properties":{{"x":{{"type":"string"}}}}}}}}"#
            ))
            .collect::<Vec<_>>()
            .join(",")
    );

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("plain", br#"{"model":"m","input":"Tell me a short joke."}"#.to_vec()),
        ("opts_snake", br#"{"model":"m","input":"Hi","system_instruction":"Be brief.","previous_interaction_id":"i1","response_mime_type":"text/plain","stream":true,"store":false,"background":false}"#.to_vec()),
        ("opts_camel", br#"{"model":"m","input":"Hi","systemInstruction":"Be brief.","previousInteractionId":"i1","responseMimeType":"text/plain"}"#.to_vec()),
        ("agent_bg", br#"{"agent":"research","input":"Deep dive","background":true,"store":false,"stream":null}"#.to_vec()),
        ("text_extra_key", br#"{"model":"m","input":"hi","extra_key":42}"#.to_vec()),
        ("turns_tools", br#"{"model":"m","input":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","name":"f","description":"d","parameters":{"type":"object"}}],"generationConfig":{"temperature":0.5,"maxOutputTokens":64},"responseModalities":["text"],"extra_key":42}"#.to_vec()),
        ("escaped_str", br#"{"model":"m\n1","input":"line1\n\"quoted\"\t\\\u00e9\uD83D\uDE00","system_instruction":"a\/b\b\f\r"}"#.to_vec()),
        ("non_ascii", "{\"model\":\"モデル\",\"input\":\"こんにちは世界 🚀 café résumé\"}".as_bytes().to_vec()),
        ("esc_key_first", br#"{"\u006dod\u0065l":"m","input":"Tell me a short joke."}"#.to_vec()),
        ("esc_key_late", br#"{"model":"m","input":"Hi","system\u0049nstruction":"Be brief.","\u0073tream":true}"#.to_vec()),
        ("pretty", b"{\n  \"model\" : \"m\",\n  \"input\" : \"Hi\",\n  \"stream\" : false\n}\n".to_vec()),
        ("surr_hi_u0041", br#"{"model":"m","input":"\uD800\u0041"}"#.to_vec()),
        ("surr_hi_u0000", br#"{"model":"m","input":"\uD800\u0000"}"#.to_vec()),
        ("surr_hi_u0041_key", br#"{"\uD800\u0041":"m","input":"hi"}"#.to_vec()),
        ("u_plus_041", br#"{"model":"m","input":"\u+041"}"#.to_vec()),
        ("esc_eacute", "{\"model\":\"m\",\"input\":\"\\é\"}".as_bytes().to_vec()),
        ("esc_rocket", "{\"model\":\"m\",\"input\":\"\\🚀\"}".as_bytes().to_vec()),
        ("raw_val_other", br#"{"model":"m","input":"hi","x":{"$serde_json::private::RawValue":"[]"}}"#.to_vec()),
        ("dup_depth128_other", format!(r#"{{"model":"m","input":"hi","x":{{"a":{},"a":0}}}}"#, nested_arr(126)).into_bytes()),
        ("flat_130_tools", format!(r#"{{"model":"m","input":"hi","tools":{flat_130_tools}}}"#).into_bytes()),
        ("flat_130_other", format!(r#"{{"model":"m","input":"hi","extra":{flat_130_items}}}"#).into_bytes()),
        ("invalid_utf8", b"{\"model\":\"m\",\"input\":\"bad\xffbyte\"}".to_vec()),
        ("depth_126", format!(r#"{{"model":"m","input":"hi","x":{}}}"#, nested_arr(126)).into_bytes()),
        ("depth_127", format!(r#"{{"model":"m","input":"hi","x":{}}}"#, nested_arr(127)).into_bytes()),
        ("empty_obj", b"{}".to_vec()),
    ];

    for (name, raw) in &cases {
        let stock_ok = serde_json::from_slice::<InteractionsRequest>(raw)
            .ok()
            .filter(|r| r.validate().is_ok());
        for (mode, body) in [
            ("single", Body::from(raw.clone())),
            ("pending_2frame", post_two_frame(raw)),
        ] {
            match (extract(body), &stock_ok) {
                (Ok(ValidatedJson(got)), Some(expected)) => {
                    assert_eq!(
                        serde_json::to_value(&got).unwrap(),
                        serde_json::to_value(expected).unwrap(),
                        "InteractionsRequest wire mismatch on {name} ({mode})"
                    );
                }
                (Err(resp), None) => {
                    assert!(
                        matches!(resp.status().as_u16(), 400 | 422),
                        "unexpected status {} on {name} ({mode})",
                        resp.status()
                    );
                    let body_bytes = rt.block_on(to_bytes(resp.into_body(), usize::MAX)).unwrap();
                    assert!(!body_bytes.is_empty(), "empty rejection body on {name}");
                }
                (Ok(_), None) => panic!("expected rejection on {name} ({mode}), got Ok"),
                (Err(resp), Some(_)) => {
                    let status = resp.status();
                    let text = String::from_utf8_lossy(
                        &rt.block_on(to_bytes(resp.into_body(), usize::MAX)).unwrap(),
                    )
                    .into_owned();
                    panic!("expected Ok on {name} ({mode}), got {status}: {text}");
                }
            }
        }
    }
}
