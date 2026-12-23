use std::fmt;

use openai_protocol::{
    common::Redacted,
    realtime_session::{
        OutputModality, RealtimeIncludeOption, RealtimeSessionClientSecret,
        RealtimeSessionCreateResponse, RealtimeSessionType,
        RealtimeTranscriptionSessionCreateResponse, RealtimeTranscriptionSessionType,
    },
};
use serde::{ser, Serialize, Serializer};

const FULL_REALTIME_JSON: &str = r#"{
  "client_secret": {"expires_at": 1700000060, "value": "ek_live_secret\"\\\n"},
  "type": "realtime",
  "audio": {
    "input": {
      "format": {"type": "audio/pcm", "rate": 24000},
      "noise_reduction": {"type": "near_field"},
      "transcription": {"language": "en", "model": "whisper-1", "prompt": "hi"},
      "turn_detection": {"type": "server_vad", "create_response": true, "idle_timeout_ms": 5000, "interrupt_response": true, "prefix_padding_ms": 300, "silence_duration_ms": 500, "threshold": 0.5}
    },
    "output": {
      "format": {"type": "audio/pcmu"},
      "speed": 1.25,
      "voice": "alloy"
    }
  },
  "include": ["item.input_audio_transcription.logprobs"],
  "instructions": "Be concise.\nRespond in audio.",
  "max_output_tokens": 512,
  "model": "gpt-4o-realtime",
  "output_modalities": ["audio", "text"],
  "prompt": {"id": "pmpt_1", "version": "2"},
  "tool_choice": "auto",
  "tools": [
    {"type": "function", "description": "Get weather", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    {"type": "mcp", "server_label": "srv", "allowed_tools": ["t1"], "authorization": "tok", "connector_id": "connector_gmail", "headers": {"x-api": "sec"}, "require_approval": "always", "server_description": "desc", "server_url": "https://mcp.example.com"}
  ],
  "tracing": {"group_id": "g1", "metadata": {"k": "v"}, "workflow_name": "wf"},
  "truncation": {"retention_ratio": 0.8, "type": "retention_ratio", "token_limits": {"post_instructions": 256}}
}"#;

#[test]
fn realtime_session_response_direct_serialize_wire_order_and_bitmasks() {
    let fixture: RealtimeSessionCreateResponse = serde_json::from_str(
        r#"{"client_secret":{"value":"ek_test_1","expires_at":1700000060},"type":"realtime","model":"m","output_modalities":["audio","text"]}"#,
    )
    .expect("fixture deserializes");
    let expected_fixture = r#"{"client_secret":{"expires_at":1700000060,"value":"ek_test_1"},"type":"realtime","model":"m","output_modalities":["audio","text"]}"#;
    assert_eq!(serde_json::to_string(&fixture).unwrap(), expected_fixture);
    assert_eq!(
        serde_json::to_vec(&fixture).unwrap(),
        expected_fixture.as_bytes()
    );
    let val = serde_json::to_value(&fixture).unwrap();
    assert_eq!(serde_json::to_string(&val).unwrap(), expected_fixture);
    assert_eq!(
        serde_json::to_string_pretty(&fixture).unwrap(),
        serde_json::to_string_pretty(&val).unwrap()
    );

    let full: RealtimeSessionCreateResponse =
        serde_json::from_str(FULL_REALTIME_JSON).expect("full response deserializes");
    let min = RealtimeSessionCreateResponse {
        client_secret: RealtimeSessionClientSecret {
            expires_at: 0,
            value: Redacted(String::new()),
        },
        r#type: RealtimeSessionType::Realtime,
        audio: None,
        include: None,
        instructions: None,
        max_output_tokens: None,
        model: None,
        output_modalities: None,
        prompt: None,
        tool_choice: None,
        tools: None,
        tracing: None,
        truncation: None,
    };
    assert_eq!(
        serde_json::to_string(&min).unwrap(),
        r#"{"client_secret":{"expires_at":0,"value":""},"type":"realtime"}"#
    );

    let full_val = serde_json::to_value(&full).unwrap();
    let full_keys: Vec<&str> = full_val
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        full_keys,
        vec![
            "client_secret",
            "type",
            "audio",
            "include",
            "instructions",
            "max_output_tokens",
            "model",
            "output_modalities",
            "prompt",
            "tool_choice",
            "tools",
            "tracing",
            "truncation",
        ]
    );
    assert_eq!(
        serde_json::to_string(&full).unwrap(),
        serde_json::to_string(&full_val).unwrap()
    );
    assert_eq!(
        serde_json::to_string_pretty(&full).unwrap(),
        serde_json::to_string_pretty(&full_val).unwrap()
    );

    for bit in 0u8..11 {
        let mut r_on = min.clone();
        let mut r_off = full.clone();
        match bit {
            0 => {
                r_on.audio = full.audio.clone();
                r_off.audio = None;
            }
            1 => {
                r_on.include = full.include.clone();
                r_off.include = None;
            }
            2 => {
                r_on.instructions = full.instructions.clone();
                r_off.instructions = None;
            }
            3 => {
                r_on.max_output_tokens = full.max_output_tokens.clone();
                r_off.max_output_tokens = None;
            }
            4 => {
                r_on.model = full.model.clone();
                r_off.model = None;
            }
            5 => {
                r_on.output_modalities = full.output_modalities.clone();
                r_off.output_modalities = None;
            }
            6 => {
                r_on.prompt = full.prompt.clone();
                r_off.prompt = None;
            }
            7 => {
                r_on.tool_choice = full.tool_choice.clone();
                r_off.tool_choice = None;
            }
            8 => {
                r_on.tools = full.tools.clone();
                r_off.tools = None;
            }
            9 => {
                r_on.tracing = full.tracing.clone();
                r_off.tracing = None;
            }
            10 => {
                r_on.truncation = full.truncation.clone();
                r_off.truncation = None;
            }
            _ => break,
        }
        for r in [&r_on, &r_off] {
            let compact = serde_json::to_string(r).unwrap();
            let v = serde_json::to_value(r).unwrap();
            assert_eq!(serde_json::to_string(&v).unwrap(), compact);
            assert_eq!(
                serde_json::to_string_pretty(r).unwrap(),
                serde_json::to_string_pretty(&v).unwrap()
            );
            let mut rt: RealtimeSessionCreateResponse = serde_json::from_str(&compact).unwrap();
            if r.output_modalities.is_none() {
                rt.output_modalities = None;
            }
            assert_eq!(serde_json::to_string(&rt).unwrap(), compact);
        }
    }

    for mask in 0u8..8 {
        let tx = RealtimeTranscriptionSessionCreateResponse {
            id: format!("sess_{mask}"),
            object: "realtime.transcription_session".into(),
            r#type: RealtimeTranscriptionSessionType::Transcription,
            audio: ((mask & 1) != 0).then(|| {
                serde_json::from_str(
                    r#"{"input":{"format":{"type":"audio/pcm","rate":24000},"noise_reduction":{"type":"far_field"},"transcription":{"language":"en","model":"whisper-1"},"turn_detection":{"type":"server_vad","prefix_padding_ms":200,"silence_duration_ms":400,"threshold":0.5}}}"#,
                )
                .unwrap()
            }),
            expires_at: ((mask & 2) != 0).then_some(1_700_000_060),
            include: ((mask & 4) != 0)
                .then(|| vec![RealtimeIncludeOption::InputAudioTranscriptionLogprobs]),
        };
        let compact = serde_json::to_string(&tx).unwrap();
        let v = serde_json::to_value(&tx).unwrap();
        assert_eq!(serde_json::to_string(&v).unwrap(), compact);
        assert_eq!(
            serde_json::to_string_pretty(&tx).unwrap(),
            serde_json::to_string_pretty(&v).unwrap()
        );
        let rt: RealtimeTranscriptionSessionCreateResponse =
            serde_json::from_str(&compact).unwrap();
        assert_eq!(serde_json::to_string(&rt).unwrap(), compact);
    }

    for cs in [
        RealtimeSessionClientSecret {
            expires_at: -1,
            value: Redacted("ek_\"\\\t\n".into()),
        },
        RealtimeSessionClientSecret {
            expires_at: i64::MAX,
            value: Redacted("ek_max".into()),
        },
    ] {
        let compact = serde_json::to_string(&cs).unwrap();
        let v = serde_json::to_value(&cs).unwrap();
        assert_eq!(serde_json::to_string(&v).unwrap(), compact);
    }
}

#[test]
fn realtime_session_response_direct_serialize_preserves_serde_data_model_events() {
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

    struct RecRef<'a> {
        out: &'a mut Vec<String>,
        hr: bool,
    }
    struct RecSeq<'a> {
        out: &'a mut Vec<String>,
        hr: bool,
    }
    struct RecMap<'a> {
        out: &'a mut Vec<String>,
        hr: bool,
    }
    struct RecStruct<'a> {
        out: &'a mut Vec<String>,
        hr: bool,
    }

    impl ser::SerializeSeq for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn end(self) -> Result<(), RecErr> {
            self.out.push("end_seq".into());
            Ok(())
        }
    }
    impl ser::SerializeTuple for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn end(self) -> Result<(), RecErr> {
            self.out.push("end_tuple".into());
            Ok(())
        }
    }
    impl ser::SerializeTupleStruct for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn end(self) -> Result<(), RecErr> {
            self.out.push("end_tuple_struct".into());
            Ok(())
        }
    }
    impl ser::SerializeTupleVariant for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn end(self) -> Result<(), RecErr> {
            self.out.push("end_tuple_var".into());
            Ok(())
        }
    }
    impl ser::SerializeMap for RecMap<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
            self.out.push("mk:".into());
            k.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            self.out.push("mv:".into());
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn end(self) -> Result<(), RecErr> {
            self.out.push("end_map".into());
            Ok(())
        }
    }
    impl ser::SerializeStruct for RecStruct<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.out.push(format!("f({key})="));
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.out.push(format!("skip({key})"));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            self.out.push("end_struct".into());
            Ok(())
        }
    }
    impl ser::SerializeStructVariant for RecStruct<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.out.push(format!("f({key})="));
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.out.push(format!("skip({key})"));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            self.out.push("end_struct_var".into());
            Ok(())
        }
    }

    impl<'a> Serializer for &'a mut RecRef<'_> {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = RecSeq<'a>;
        type SerializeTuple = RecSeq<'a>;
        type SerializeTupleStruct = RecSeq<'a>;
        type SerializeTupleVariant = RecSeq<'a>;
        type SerializeMap = RecMap<'a>;
        type SerializeStruct = RecStruct<'a>;
        type SerializeStructVariant = RecStruct<'a>;

        fn is_human_readable(&self) -> bool {
            self.hr
        }
        fn serialize_bool(self, v: bool) -> Result<(), RecErr> {
            self.out.push(format!("bool({v})"));
            Ok(())
        }
        fn serialize_i8(self, v: i8) -> Result<(), RecErr> {
            self.out.push(format!("i8({v})"));
            Ok(())
        }
        fn serialize_i16(self, v: i16) -> Result<(), RecErr> {
            self.out.push(format!("i16({v})"));
            Ok(())
        }
        fn serialize_i32(self, v: i32) -> Result<(), RecErr> {
            self.out.push(format!("i32({v})"));
            Ok(())
        }
        fn serialize_i64(self, v: i64) -> Result<(), RecErr> {
            self.out.push(format!("i64({v})"));
            Ok(())
        }
        fn serialize_u8(self, v: u8) -> Result<(), RecErr> {
            self.out.push(format!("u8({v})"));
            Ok(())
        }
        fn serialize_u16(self, v: u16) -> Result<(), RecErr> {
            self.out.push(format!("u16({v})"));
            Ok(())
        }
        fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
            self.out.push(format!("u32({v})"));
            Ok(())
        }
        fn serialize_u64(self, v: u64) -> Result<(), RecErr> {
            self.out.push(format!("u64({v})"));
            Ok(())
        }
        fn serialize_f32(self, v: f32) -> Result<(), RecErr> {
            self.out.push(format!("f32({v})"));
            Ok(())
        }
        fn serialize_f64(self, v: f64) -> Result<(), RecErr> {
            self.out.push(format!("f64({v})"));
            Ok(())
        }
        fn serialize_char(self, v: char) -> Result<(), RecErr> {
            self.out.push(format!("char({v})"));
            Ok(())
        }
        fn serialize_str(self, v: &str) -> Result<(), RecErr> {
            self.out.push(format!("str({v:?})"));
            Ok(())
        }
        fn serialize_bytes(self, v: &[u8]) -> Result<(), RecErr> {
            self.out.push(format!("bytes({})", v.len()));
            Ok(())
        }
        fn serialize_none(self) -> Result<(), RecErr> {
            self.out.push("None".into());
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), RecErr> {
            self.out.push("Some(".into());
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })?;
            self.out.push(")".into());
            Ok(())
        }
        fn serialize_unit(self) -> Result<(), RecErr> {
            self.out.push("unit".into());
            Ok(())
        }
        fn serialize_unit_struct(self, n: &'static str) -> Result<(), RecErr> {
            self.out.push(format!("unit_struct({n})"));
            Ok(())
        }
        fn serialize_unit_variant(
            self,
            n: &'static str,
            i: u32,
            v: &'static str,
        ) -> Result<(), RecErr> {
            self.out.push(format!("unit_var({n}::{v}#{i})"));
            Ok(())
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            n: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.out.push(format!("nt({n})"));
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            n: &'static str,
            i: u32,
            var: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.out.push(format!("nt_var({n}::{var}#{i})"));
            v.serialize(&mut RecRef {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<RecSeq<'a>, RecErr> {
            self.out.push(format!("seq({len:?})"));
            Ok(RecSeq {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_tuple(self, len: usize) -> Result<RecSeq<'a>, RecErr> {
            self.out.push(format!("tuple({len})"));
            Ok(RecSeq {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_tuple_struct(self, n: &'static str, len: usize) -> Result<RecSeq<'a>, RecErr> {
            self.out.push(format!("tuple_struct({n},{len})"));
            Ok(RecSeq {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_tuple_variant(
            self,
            n: &'static str,
            i: u32,
            v: &'static str,
            len: usize,
        ) -> Result<RecSeq<'a>, RecErr> {
            self.out.push(format!("tuple_var({n}::{v}#{i},{len})"));
            Ok(RecSeq {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_map(self, len: Option<usize>) -> Result<RecMap<'a>, RecErr> {
            self.out.push(format!("map({len:?})"));
            Ok(RecMap {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_struct(self, n: &'static str, len: usize) -> Result<RecStruct<'a>, RecErr> {
            self.out.push(format!("struct({n},{len})"));
            Ok(RecStruct {
                out: self.out,
                hr: self.hr,
            })
        }
        fn serialize_struct_variant(
            self,
            n: &'static str,
            i: u32,
            v: &'static str,
            len: usize,
        ) -> Result<RecStruct<'a>, RecErr> {
            self.out.push(format!("struct_var({n}::{v}#{i},{len})"));
            Ok(RecStruct {
                out: self.out,
                hr: self.hr,
            })
        }
    }

    fn events<T: Serialize>(v: &T, hr: bool) -> String {
        let mut out = Vec::new();
        v.serialize(&mut RecRef { out: &mut out, hr }).unwrap();
        out.join(" | ")
    }

    let fixture: RealtimeSessionCreateResponse = serde_json::from_str(
        r#"{"client_secret":{"value":"ek_test_1","expires_at":1700000060},"type":"realtime","model":"m","output_modalities":["audio","text"]}"#,
    )
    .unwrap();
    let minimal = RealtimeSessionCreateResponse {
        client_secret: RealtimeSessionClientSecret {
            expires_at: 0,
            value: Redacted(String::new()),
        },
        r#type: RealtimeSessionType::Realtime,
        audio: None,
        include: None,
        instructions: None,
        max_output_tokens: None,
        model: None,
        output_modalities: None,
        prompt: None,
        tool_choice: None,
        tools: None,
        tracing: None,
        truncation: None,
    };
    let full: RealtimeSessionCreateResponse = serde_json::from_str(FULL_REALTIME_JSON).unwrap();
    let tx_min = RealtimeTranscriptionSessionCreateResponse {
        id: "sess_0".into(),
        object: "realtime.transcription_session".into(),
        r#type: RealtimeTranscriptionSessionType::Transcription,
        audio: None,
        expires_at: None,
        include: None,
    };
    let tx_full = RealtimeTranscriptionSessionCreateResponse {
        id: "sess_7".into(),
        object: "realtime.transcription_session".into(),
        r#type: RealtimeTranscriptionSessionType::Transcription,
        audio: Some(
            serde_json::from_str(
                r#"{"input":{"format":{"type":"audio/pcm","rate":24000},"noise_reduction":{"type":"far_field"},"transcription":{"language":"en","model":"whisper-1"},"turn_detection":{"type":"server_vad","prefix_padding_ms":200,"silence_duration_ms":400,"threshold":0.5}}}"#,
            )
            .unwrap(),
        ),
        expires_at: Some(1_700_000_060),
        include: Some(vec![RealtimeIncludeOption::InputAudioTranscriptionLogprobs]),
    };

    for hr in [true, false] {
        assert_eq!(
            events(&fixture, hr),
            r#"struct(RealtimeSessionCreateResponse,4) | f(client_secret)= | struct(RealtimeSessionClientSecret,2) | f(expires_at)= | i64(1700000060) | f(value)= | nt(Redacted) | str("ek_test_1") | end_struct | f(type)= | unit_var(RealtimeSessionType::realtime#0) | skip(audio) | skip(include) | skip(instructions) | skip(max_output_tokens) | f(model)= | Some( | str("m") | ) | f(output_modalities)= | Some( | seq(Some(2)) | unit_var(OutputModality::audio#1) | unit_var(OutputModality::text#0) | end_seq | ) | skip(prompt) | skip(tool_choice) | skip(tools) | skip(tracing) | skip(truncation) | end_struct"#
        );
        assert_eq!(
            events(&minimal, hr),
            r#"struct(RealtimeSessionCreateResponse,2) | f(client_secret)= | struct(RealtimeSessionClientSecret,2) | f(expires_at)= | i64(0) | f(value)= | nt(Redacted) | str("") | end_struct | f(type)= | unit_var(RealtimeSessionType::realtime#0) | skip(audio) | skip(include) | skip(instructions) | skip(max_output_tokens) | skip(model) | skip(output_modalities) | skip(prompt) | skip(tool_choice) | skip(tools) | skip(tracing) | skip(truncation) | end_struct"#
        );
        assert_eq!(
            events(&minimal.client_secret, hr),
            r#"struct(RealtimeSessionClientSecret,2) | f(expires_at)= | i64(0) | f(value)= | nt(Redacted) | str("") | end_struct"#
        );
        assert_eq!(
            events(&tx_min, hr),
            r#"struct(RealtimeTranscriptionSessionCreateResponse,3) | f(id)= | str("sess_0") | f(object)= | str("realtime.transcription_session") | f(type)= | unit_var(RealtimeTranscriptionSessionType::transcription#0) | skip(audio) | skip(expires_at) | skip(include) | end_struct"#
        );
        assert_eq!(
            events(&tx_full, hr),
            r#"struct(RealtimeTranscriptionSessionCreateResponse,6) | f(id)= | str("sess_7") | f(object)= | str("realtime.transcription_session") | f(type)= | unit_var(RealtimeTranscriptionSessionType::transcription#0) | f(audio)= | Some( | struct(RealtimeTranscriptionSessionResponseAudio,1) | f(input)= | Some( | struct(RealtimeTranscriptionSessionResponseAudioConfigInput,4) | f(format)= | Some( | struct(RealtimeAudioFormats,2) | f(type)= | str("audio/pcm") | f(rate)= | Some( | u32(24000) | ) | end_struct | ) | f(noise_reduction)= | Some( | struct(NoiseReduction,1) | f(type)= | unit_var(NoiseReductionType::far_field#1) | end_struct | ) | f(transcription)= | Some( | struct(AudioTranscription,2) | f(language)= | Some( | str("en") | ) | f(model)= | Some( | str("whisper-1") | ) | skip(prompt) | end_struct | ) | f(turn_detection)= | Some( | struct(RealtimeTranscriptionSessionTurnDetection,4) | f(type)= | str("server_vad") | f(prefix_padding_ms)= | Some( | u32(200) | ) | f(silence_duration_ms)= | Some( | u32(400) | ) | f(threshold)= | Some( | f64(0.5) | ) | end_struct | ) | end_struct | ) | end_struct | ) | f(expires_at)= | Some( | i64(1700000060) | ) | f(include)= | Some( | seq(Some(1)) | unit_var(RealtimeIncludeOption::item.input_audio_transcription.logprobs#0) | end_seq | ) | end_struct"#
        );
        let full_ev = events(&full, hr);
        assert!(full_ev.starts_with("struct(RealtimeSessionCreateResponse,13) | f(client_secret)="));
        for field in [
            "f(audio)= | Some(",
            "f(include)= | Some(",
            "f(instructions)= | Some(",
            "f(max_output_tokens)= | Some(",
            "f(model)= | Some(",
            "f(output_modalities)= | Some(",
            "f(prompt)= | Some(",
            "f(tool_choice)= | Some(",
            "f(tools)= | Some(",
            "f(tracing)= | Some(",
            "f(truncation)= | Some(",
        ] {
            assert!(full_ev.contains(field), "missing {field} in {full_ev}");
        }
        assert!(!full_ev.contains("skip(audio)"));
    }

    let mut with_empty_mods = fixture;
    with_empty_mods.output_modalities = Some(Vec::<OutputModality>::new());
    assert!(events(&with_empty_mods, true)
        .contains("f(output_modalities)= | Some( | seq(Some(0)) | end_seq | )"));
}

#[cfg(feature = "axum")]
#[test]
fn realtime_session_validated_json_direct_fast_path_matches_serde_parity() {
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
    use openai_protocol::{
        realtime_session::RealtimeSessionCreateRequest, validated::ValidatedJson,
    };
    use tokio::runtime::Builder;
    use validator::Validate;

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
        rt.block_on(ValidatedJson::<RealtimeSessionCreateRequest>::from_request(
            req,
            &(),
        ))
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
        ("plain", br#"{"type":"realtime","model":"m"}"#.to_vec()),
        ("instructions", br#"{"type":"realtime","model":"gpt-4o-realtime","instructions":"Be concise."}"#.to_vec()),
        ("all_opts", br#"{"type":"realtime","model":"gpt-4o-realtime","instructions":"Hi","output_modalities":["text"],"max_output_tokens":256,"tracing":"auto","truncation":"auto","include":["item.input_audio_transcription.logprobs"]}"#.to_vec()),
        ("output_mod_null", br#"{"type":"realtime","model":"m","output_modalities":null}"#.to_vec()),
        ("unknown_keys", br#"{"extra":1,"model":"gpt-4o-realtime","type":"realtime","extra2":{"a":[1,2]},"extra3":"str"}"#.to_vec()),
        ("escaped_str", br#"{"type":"r\u0065altime","model":"m\n1","instructions":"line1\n\"hi\"\u00e9\uD83D\uDE00"}"#.to_vec()),
        ("non_ascii", "{\"type\":\"realtime\",\"model\":\"モデル\",\"instructions\":\"こんにちは 🚀\"}".as_bytes().to_vec()),
        ("esc_key_first", br#"{"\u0074ype":"realtime","model":"m"}"#.to_vec()),
        ("esc_key_late", br#"{"type":"realtime","model":"m","inst\u0072uctions":"Be brief."}"#.to_vec()),
        ("pretty", b"{\n  \"type\" : \"realtime\",\n  \"model\" : \"m\",\n  \"instructions\" : \"Be concise.\"\n}\n".to_vec()),
        ("surr_hi_u0041", br#"{"type":"realtime","model":"\uD800\u0041"}"#.to_vec()),
        ("surr_hi_u0041_skip", br#"{"type":"realtime","model":"m","x":"\uD800\u0041"}"#.to_vec()),
        ("u_plus_041", br#"{"type":"realtime","model":"\u+041"}"#.to_vec()),
        ("esc_eacute", "{\"type\":\"realtime\",\"model\":\"\\é\"}".as_bytes().to_vec()),
        ("esc_rocket", "{\"type\":\"realtime\",\"model\":\"\\🚀\"}".as_bytes().to_vec()),
        ("raw_val_unknown", br#"{"type":"realtime","model":"m","x":{"$serde_json::private::RawValue":"[]"}}"#.to_vec()),
        ("flat_130_unknown", format!(r#"{{"type":"realtime","model":"m","extra":{flat_130_items}}}"#).into_bytes()),
        ("flat_130_tools", format!(r#"{{"type":"realtime","model":"m","tools":{flat_130_tools}}}"#).into_bytes()),
        ("tool_choice_depth_125", format!(r#"{{"type":"realtime","model":"m","tool_choice":{{"type":"function","name":"f","x":{}}}}}"#, nested_arr(125)).into_bytes()),
        ("tool_choice_depth_126", format!(r#"{{"type":"realtime","model":"m","tool_choice":{{"type":"function","name":"f","x":{}}}}}"#, nested_arr(126)).into_bytes()),
        ("tools_depth_124", format!(r#"{{"type":"realtime","model":"m","tools":{{"type":"function","name":"f","parameters":{{"items":{}}}}}}}"#, nested_arr(124)).into_bytes()),
        ("tools_depth_125", format!(r#"{{"type":"realtime","model":"m","tools":{{"type":"function","name":"f","parameters":{{"items":{}}}}}}}"#, nested_arr(125)).into_bytes()),
        ("tools_seq_depth_125", format!(r#"{{"type":"realtime","model":"m","tools":["function",null,null,{}]}}"#, nested_arr(125)).into_bytes()),
        ("tools_seq_depth_126", format!(r#"{{"type":"realtime","model":"m","tools":["function",null,null,{}]}}"#, nested_arr(126)).into_bytes()),
        ("unknown_depth_126", format!(r#"{{"type":"realtime","model":"m","x":{}}}"#, nested_arr(126)).into_bytes()),
        ("unknown_depth_127", format!(r#"{{"type":"realtime","model":"m","x":{}}}"#, nested_arr(127)).into_bytes()),
        ("unknown_depth_128", format!(r#"{{"type":"realtime","model":"m","x":{}}}"#, nested_arr(128)).into_bytes()),
        ("invalid_utf8", b"{\"type\":\"realtime\",\"model\":\"bad\xffbyte\"}".to_vec()),
        ("empty_obj", b"{}".to_vec()),
    ];

    for (name, raw) in &cases {
        let stock_ok = serde_json::from_slice::<RealtimeSessionCreateRequest>(raw)
            .ok()
            .filter(|r| r.validate().is_ok());
        match *name {
            "tools_depth_124" => assert!(stock_ok.is_some(), "tools_depth_124 must be accepted"),
            "tools_depth_125" => assert!(stock_ok.is_none(), "tools_depth_125 must be rejected"),
            _ => {}
        }
        for (mode, body) in [
            ("single", Body::from(raw.clone())),
            ("pending_2frame", post_two_frame(raw)),
        ] {
            match (extract(body), &stock_ok) {
                (Ok(ValidatedJson(got)), Some(expected)) => {
                    assert_eq!(
                        serde_json::to_value(&got).unwrap(),
                        serde_json::to_value(expected).unwrap(),
                        "RealtimeSessionCreateRequest wire mismatch on {name} ({mode})"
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
