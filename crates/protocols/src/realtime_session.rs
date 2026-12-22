// OpenAI Realtime Session API types: https://platform.openai.com/docs/api-reference/realtime

use std::{collections::HashMap, fmt};

use serde::{
    de::{self, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::Value;
use validator::{Validate, ValidateArgs, ValidationError, ValidationErrors};

use crate::{
    common::{Redacted, ResponsePrompt, ToolReference},
    validated::Normalizable,
};

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize)]
pub struct RealtimeSessionCreateRequest {
    #[serde(rename = "type")]
    pub r#type: RealtimeSessionType,
    pub audio: Option<RealtimeAudioConfig>,
    pub include: Option<Vec<RealtimeIncludeOption>>,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<MaxOutputTokens>,
    pub model: Option<String>,
    #[serde(default = "audio")]
    pub output_modalities: Option<Vec<OutputModality>>,
    pub prompt: Option<ResponsePrompt>,
    pub tool_choice: Option<RealtimeToolChoiceConfig>,
    pub tools: Option<RealtimeToolsConfig>,
    pub tracing: Option<RealtimeTracingConfig>,
    pub truncation: Option<RealtimeTruncation>,
}

impl Normalizable for RealtimeSessionCreateRequest {}

#[cold]
#[inline(never)]
fn has_non_whitespace_unicode(s: &str) -> bool {
    !s.trim().is_empty()
}

#[inline(always)]
fn has_non_whitespace(s: &str) -> bool {
    for &b in s.as_bytes() {
        if b >= 0x80 {
            return has_non_whitespace_unicode(s);
        }
        if !matches!(b, b' ' | b'\t'..=b'\r') {
            return true;
        }
    }
    false
}

#[cold]
#[inline(never)]
fn missing_model_errors(code: &'static str) -> ValidationErrors {
    let mut errors = ValidationErrors::new();
    errors.add("__all__", ValidationError::new(code));
    errors
}

impl Validate for RealtimeSessionCreateRequest {
    #[inline(always)]
    fn validate(&self) -> Result<(), ValidationErrors> {
        if self.model.as_deref().is_some_and(has_non_whitespace) {
            return Ok(());
        }
        Err(missing_model_errors("model is required"))
    }
}

impl<'v_a> ValidateArgs<'v_a> for RealtimeSessionCreateRequest {
    type Args = ();

    #[inline(always)]
    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        self.validate()
    }
}

#[inline(always)]
fn write_fresh_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

macro_rules! realtime_session_optional_fields {
    ( $( $variant:ident => $field:ident ),* $(,)? ) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum RealtimeSessionField {
            Type = 0,
            Model = 1,
            $( $variant, )*
        }

        impl RealtimeSessionField {
            const FIELDS: &'static [&'static str] = &[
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
            ];

            #[inline(always)]
            const fn bit(self) -> u16 {
                1u16 << (self as u8)
            }

            #[cold]
            const fn name(self) -> &'static str {
                match self {
                    Self::Type => "type",
                    Self::Model => "model",
                    $( Self::$variant => stringify!($field), )*
                }
            }

            #[inline(never)]
            fn from_str_optional(key: &str) -> Option<Self> {
                match key {
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }

            #[inline]
            fn from_str(key: &str) -> Option<Self> {
                match key {
                    "type" => Some(Self::Type),
                    "model" => Some(Self::Model),
                    other => Self::from_str_optional(other),
                }
            }
        }

        // Compile-time exhaustiveness guard for RealtimeSessionCreateRequest fields;
        // wire names live in RealtimeSessionField/RealtimeKeySeed, and heap-owning defaults
        // (such as output_modalities via audio()) are written after parsing when absent.
        const _: fn(&RealtimeSessionCreateRequest) = |req| {
            let RealtimeSessionCreateRequest {
                r#type: _,
                model: _,
                $( $field: _, )*
            } = req;
        };

        /// No slot owns heap data, so `write_fresh_field` never leaks.
        #[inline(always)]
        fn wire_default_realtime_session() -> RealtimeSessionCreateRequest {
            RealtimeSessionCreateRequest {
                r#type: RealtimeSessionType::Realtime,
                model: None,
                $( $field: None, )*
            }
        }

        #[cold]
        #[inline(never)]
        fn finish_realtime_session_with_optional_fields<'de, A: de::MapAccess<'de>>(
            mut field: RealtimeSessionField,
            mut map: A,
            req: &mut RealtimeSessionCreateRequest,
            mut seen: u16,
        ) -> Result<(), A::Error> {
            seen |= field.bit();

            loop {
                match field {
                    RealtimeSessionField::Type => {
                        let _: RealtimeSessionType = map.next_value()?;
                    }
                    RealtimeSessionField::Model => {
                        write_fresh_field(&mut req.model, map.next_value()?);
                    }
                    $(
                        RealtimeSessionField::$variant => {
                            write_fresh_field(&mut req.$field, map.next_value()?);
                        }
                    )*
                }

                loop {
                    let Some(next) = map.next_key_seed(RealtimeKeySeed::<false>)? else {
                        if seen & RealtimeSessionField::Type.bit() == 0 {
                            return Err(de::Error::missing_field("type"));
                        }
                        if seen & RealtimeSessionField::OutputModalities.bit() == 0 {
                            write_fresh_field(&mut req.output_modalities, audio());
                        }
                        return Ok(());
                    };
                    match next {
                        Some(known) => {
                            let bit = known.bit();
                            if seen & bit != 0 {
                                return Err(de::Error::duplicate_field(known.name()));
                            }
                            seen |= bit;
                            field = known;
                            break;
                        }
                        None => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
            }
        }

        #[cfg(feature = "axum")]
        #[inline(always)]
        fn read_realtime_optional<'a>(f: RealtimeSessionField, req: &mut RealtimeSessionCreateRequest, v: &'a str, g: bool) -> Result<&'a str, bool> {
            use RealtimeSessionField as F;
            if matches!(f, F::Instructions) { return dj::opt_str(v, &mut req.instructions); }
            match f {
                F::Type => { let mut s = String::new(); dj::read_str(v, &mut s).filter(|_| s == "realtime").ok_or(false) }
                F::Model => dj::opt_str(v, &mut req.model),
                $( F::$variant => dj::into(v, &mut req.$field, g), )*
            }
        }
    };
}

#[cfg(feature = "axum")]
use crate::interactions::direct_json as dj;

realtime_session_optional_fields! {
    Audio => audio,
    Include => include,
    Instructions => instructions,
    MaxOutputTokens => max_output_tokens,
    OutputModalities => output_modalities,
    Prompt => prompt,
    ToolChoice => tool_choice,
    Tools => tools,
    Tracing => tracing,
    Truncation => truncation,
}

#[cfg(feature = "axum")]
#[inline(always)]
pub(crate) fn typed_poll_realtime_session<B: Into<bytes::Bytes>>(
    bytes: B,
) -> dj::DirectPoll<RealtimeSessionCreateRequest> {
    use wire_default_realtime_session as wd;
    use RealtimeSessionField as F;
    type R = RealtimeSessionCreateRequest;

    #[inline(never)]
    fn cold(rest: &str, seen: u16, seed: impl FnOnce(&mut R)) -> Result<dj::DirectPoll<R>, bool> {
        dj::cold_obj(
            rest,
            seen,
            wd,
            seed,
            |req, seen, key, v| {
                let Some(f) = F::from_str(key) else {
                    let s = dj::fj::skip_unknown(v);
                    return s
                        .or_else(|| dj::serde_val::<de::IgnoredAny>(v).map(|(_, n)| n))
                        .ok_or(false);
                };
                let bit = f.bit();
                (*seen & bit == 0).then_some(()).ok_or(false)?;
                *seen |= bit;
                read_realtime_optional(f, req, v, v.starts_with(['{', '[']))
            },
            |req, seen| {
                if seen & F::OutputModalities.bit() == 0 {
                    req.output_modalities = audio();
                }
                seen & F::Type.bit() != 0
            },
        )
    }

    let bytes = bytes.into();
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return dj::poll_stock_ready(bytes);
    };
    let model = match dj::pair(text, "\"type\"", "\"model\"", Some("\"realtime\"")) {
        Some(Ok((_, m))) if has_non_whitespace(m) => m.to_owned(),
        None => return dj::poll_stock_ready(bytes),
        Some(res) => {
            if let Err(((t, m), rest)) = res {
                let c = dj::starts_compound(rest);
                if rest.len() < 254
                    || !c.is_some_and(|(k, v)| v == b'{' && F::from_str(k).is_some())
                {
                    let s = u16::from(t.is_some()) | (u16::from(m.is_some()) << 1);
                    let f = |r: &mut R| r.model = m.map(str::to_owned).or_else(|| r.model.take());
                    match cold(rest, s, f) {
                        Ok(p) => return p,
                        Err(false) => return dj::poll_stock_ready(bytes),
                        Err(true) => {}
                    }
                }
            }
            let out = dj::poll_in_place(text, wd, |r, d| r.deserialize_into(d));
            if out.is_ready() {
                return out;
            }
            drop(out);
            return dj::poll_stock_ready(bytes);
        }
    };
    drop(bytes);
    let mut out = dj::Poll::Ready(Ok(dj::ValidatedJson(wd())));
    if let dj::Poll::Ready(Ok(dj::ValidatedJson(req))) = &mut out {
        (req.model, req.output_modalities) = (Some(model), audio());
        debug_assert!(req.validate().is_ok());
    }
    out
}

struct RealtimeKeySeed<const FAST: bool>;

impl<'de, const FAST: bool> de::DeserializeSeed<'de> for RealtimeKeySeed<FAST> {
    type Value = Option<RealtimeSessionField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de, const FAST: bool> Visitor<'de> for RealtimeKeySeed<FAST> {
    type Value = Option<RealtimeSessionField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if FAST {
            match value {
                "type" => Ok(Some(RealtimeSessionField::Type)),
                "model" => Ok(Some(RealtimeSessionField::Model)),
                other => Ok(RealtimeSessionField::from_str_optional(other)),
            }
        } else {
            Ok(RealtimeSessionField::from_str(value))
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    #[inline(always)]
    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        self.visit_str(&value)
    }

    #[cold]
    fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
        Ok(std::str::from_utf8(value)
            .ok()
            .and_then(RealtimeSessionField::from_str))
    }
}

impl RealtimeSessionCreateRequest {
    fn deserialize_into<'de, D: Deserializer<'de>>(&mut self, de: D) -> Result<(), D::Error> {
        struct RealtimeSessionCreateRequestVisitor<'a>(&'a mut RealtimeSessionCreateRequest);

        impl<'de> Visitor<'de> for RealtimeSessionCreateRequestVisitor<'_> {
            type Value = ();

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("struct RealtimeSessionCreateRequest")
            }

            #[cold]
            #[inline(never)]
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
                const EXPECTING: &str = "struct RealtimeSessionCreateRequest with 12 elements";
                macro_rules! next_req {
                    ($idx:expr) => {
                        seq.next_element()?
                            .ok_or_else(|| de::Error::invalid_length($idx, &EXPECTING))?
                    };
                }
                let req = self.0;
                req.r#type = next_req!(0);
                write_fresh_field(&mut req.audio, next_req!(1));
                write_fresh_field(&mut req.include, next_req!(2));
                write_fresh_field(&mut req.instructions, next_req!(3));
                write_fresh_field(&mut req.max_output_tokens, next_req!(4));
                write_fresh_field(&mut req.model, next_req!(5));
                write_fresh_field(
                    &mut req.output_modalities,
                    seq.next_element()?.unwrap_or_else(audio),
                );
                write_fresh_field(&mut req.prompt, next_req!(7));
                write_fresh_field(&mut req.tool_choice, next_req!(8));
                write_fresh_field(&mut req.tools, next_req!(9));
                write_fresh_field(&mut req.tracing, next_req!(10));
                write_fresh_field(&mut req.truncation, next_req!(11));
                Ok(())
            }

            #[inline]
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                let req = self.0;
                let mut seen: u16 = 0;

                while let Some(field) = map.next_key_seed(RealtimeKeySeed::<true>)? {
                    match field {
                        Some(RealtimeSessionField::Type) => {
                            if seen & RealtimeSessionField::Type.bit() != 0 {
                                return Err(de::Error::duplicate_field("type"));
                            }
                            let _: RealtimeSessionType = map.next_value()?;
                            seen |= RealtimeSessionField::Type.bit();
                        }
                        Some(RealtimeSessionField::Model) => {
                            if seen & RealtimeSessionField::Model.bit() != 0 {
                                return Err(de::Error::duplicate_field("model"));
                            }
                            write_fresh_field(&mut req.model, map.next_value()?);
                            seen |= RealtimeSessionField::Model.bit();
                        }
                        Some(optional) => {
                            return finish_realtime_session_with_optional_fields(
                                optional, map, req, seen,
                            );
                        }
                        None => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                if seen & RealtimeSessionField::Type.bit() == 0 {
                    return Err(de::Error::missing_field("type"));
                }

                write_fresh_field(&mut req.output_modalities, audio());
                Ok(())
            }
        }

        de.deserialize_struct(
            "RealtimeSessionCreateRequest",
            RealtimeSessionField::FIELDS,
            RealtimeSessionCreateRequestVisitor(self),
        )
    }
}

impl<'de> Deserialize<'de> for RealtimeSessionCreateRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut out: Result<Self, D::Error> = Ok(wire_default_realtime_session());
        if let Ok(req) = &mut out {
            if let Err(err) = req.deserialize_into(deserializer) {
                out = Err(err);
            }
        }
        out
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize)]
pub struct RealtimeSessionCreateResponse {
    pub client_secret: RealtimeSessionClientSecret,
    #[serde(rename = "type")]
    pub r#type: RealtimeSessionType,
    pub audio: Option<RealtimeAudioConfig>,
    pub include: Option<Vec<RealtimeIncludeOption>>,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<MaxOutputTokens>,
    pub model: Option<String>,
    #[serde(default = "audio")]
    pub output_modalities: Option<Vec<OutputModality>>,
    pub prompt: Option<ResponsePrompt>,
    pub tool_choice: Option<RealtimeToolChoiceConfig>,
    pub tools: Option<Vec<RealtimeToolsConfig>>,
    pub tracing: Option<RealtimeTracingConfig>,
    pub truncation: Option<RealtimeTruncation>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, Validate)]
#[validate(schema(function = "validate_transcription_session_create_request"))]
pub struct RealtimeTranscriptionSessionCreateRequest {
    #[serde(rename = "type")]
    pub r#type: RealtimeTranscriptionSessionType,
    pub audio: Option<RealtimeTranscriptionSessionAudio>,
    pub include: Option<Vec<RealtimeIncludeOption>>,
    pub model: Option<String>,
    pub language: Option<String>,
    pub prompt: Option<String>,
}

impl Normalizable for RealtimeTranscriptionSessionCreateRequest {
    // Use default no-op implementation
}

fn validate_transcription_session_create_request(
    req: &RealtimeTranscriptionSessionCreateRequest,
) -> Result<(), ValidationError> {
    let has_model = req.model.as_deref().is_some_and(|m| !m.trim().is_empty());
    if !has_model {
        return Err(ValidationError::new("model is required"));
    }
    Ok(())
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize)]
pub struct RealtimeTranscriptionSessionCreateResponse {
    pub id: String,
    pub object: String,
    #[serde(rename = "type")]
    pub r#type: RealtimeTranscriptionSessionType,
    pub audio: Option<RealtimeTranscriptionSessionResponseAudio>,
    pub expires_at: Option<i64>,
    pub include: Option<Vec<RealtimeIncludeOption>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum RealtimeAudioFormats {
    #[serde(rename = "audio/pcm")]
    Pcm {
        /// Sample rate. Only 24000 is supported.
        #[serde(skip_serializing_if = "Option::is_none")]
        rate: Option<u32>,
    },
    #[serde(rename = "audio/pcmu")]
    Pcmu,
    #[serde(rename = "audio/pcma")]
    Pcma,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscription {
    pub language: Option<String>,
    pub model: Option<String>,
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseReductionType {
    NearField,
    FarField,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoiseReduction {
    #[serde(rename = "type")]
    pub r#type: NoiseReductionType,
}

/// For `semantic_vad` only; `auto` (the default) equals `medium`. Max timeouts: `low` 8s, `medium`
/// 4s, `high` 2s.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SemanticVadEagerness {
    Low,
    Medium,
    High,
    #[default]
    Auto,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TurnDetection {
    #[serde(rename = "server_vad")]
    ServerVad {
        create_response: Option<bool>,
        idle_timeout_ms: Option<u32>,
        interrupt_response: Option<bool>,
        prefix_padding_ms: Option<u32>,
        silence_duration_ms: Option<u32>,
        threshold: Option<f64>,
    },
    #[serde(rename = "semantic_vad")]
    SemanticVad {
        create_response: Option<bool>,
        eagerness: Option<SemanticVadEagerness>,
        interrupt_response: Option<bool>,
    },
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum RealtimeTranscriptionSessionTurnDetection {
    #[serde(rename = "server_vad")]
    ServerVad {
        prefix_padding_ms: Option<u32>,
        silence_duration_ms: Option<u32>,
        threshold: Option<f64>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Voice {
    VoiceIDsShared(String),
    Custom { id: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputModality {
    Text,
    Audio,
}

#[inline(always)]
#[expect(
    clippy::unnecessary_wraps,
    reason = "must return Option to match serde default field type"
)]
fn audio() -> Option<Vec<OutputModality>> {
    Some(vec![OutputModality::Audio])
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TracingConfig {
    pub group_id: Option<String>,
    pub metadata: Option<Value>,
    pub workflow_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TracingMode {
    #[serde(rename = "auto")]
    Auto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RealtimeTracingConfig {
    Mode(TracingMode),
    Config(TracingConfig),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names match OpenAI Realtime API spec"
)]
pub enum ConnectorId {
    ConnectorDropbox,
    ConnectorGmail,
    ConnectorGooglecalendar,
    ConnectorGoogledrive,
    ConnectorMicrosoftteams,
    ConnectorOutlookcalendar,
    ConnectorOutlookemail,
    ConnectorSharepoint,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum RealtimeToolsConfig {
    #[serde(rename = "function")]
    RealtimeFunctionTool {
        description: Option<String>,
        name: Option<String>,
        parameters: Option<Value>,
    },
    #[serde(rename = "mcp")]
    McpTool {
        server_label: String,
        allowed_tools: Option<McpAllowedTools>,
        authorization: Option<Redacted>,
        connector_id: Option<ConnectorId>,
        headers: Option<HashMap<String, Redacted>>,
        require_approval: Option<McpToolApproval>,
        server_description: Option<String>,
        server_url: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum McpAllowedTools {
    List(Vec<String>),
    Filter(McpToolFilter),
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolFilter {
    pub read_only: Option<bool>,
    pub tool_names: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum McpToolApproval {
    Setting(McpToolApprovalSetting),
    Filter(McpToolApprovalFilter),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpToolApprovalSetting {
    Always,
    Never,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolApprovalFilter {
    pub always: Option<McpToolFilter>,
    pub never: Option<McpToolFilter>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RealtimeToolChoiceConfig {
    Options(ToolChoiceOptions),
    Reference(ToolReference),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceOptions {
    None,
    Auto,
    Required,
}

/// Integer token limit (1–4096) or `"inf"` for the maximum available tokens.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MaxOutputTokens {
    Integer(u32),
    Inf(InfMarker),
}

impl Default for MaxOutputTokens {
    fn default() -> Self {
        Self::Inf(InfMarker::Inf)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum InfMarker {
    #[serde(rename = "inf")]
    Inf,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TruncationTokenLimits {
    pub post_instructions: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RetentionRatioTruncationType {
    #[serde(rename = "retention_ratio")]
    RetentionRatio,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetentionRatioTruncation {
    pub retention_ratio: f64,
    #[serde(rename = "type")]
    pub r#type: RetentionRatioTruncationType,
    pub token_limits: Option<TruncationTokenLimits>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TruncationMode {
    #[default]
    Auto,
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RealtimeTruncation {
    Mode(TruncationMode),
    RetentionRatio(RetentionRatioTruncation),
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, Validate)]
#[validate(schema(function = "validate_client_secret_create_request"))]
pub struct RealtimeClientSecretCreateRequest {
    pub session: RealtimeSessionCreateRequest,
}

impl Normalizable for RealtimeClientSecretCreateRequest {}

fn validate_client_secret_create_request(
    req: &RealtimeClientSecretCreateRequest,
) -> Result<(), ValidationError> {
    let has_model = req
        .session
        .model
        .as_deref()
        .is_some_and(|m| !m.trim().is_empty());
    if !has_model {
        return Err(ValidationError::new("session.model is required"));
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize)]
pub struct RealtimeSessionClientSecret {
    pub expires_at: i64,
    pub value: Redacted,
}

// Direct `Serialize` impls for Realtime session response types: per-slot wrappers
// inline hot fields while keeping optional sub-structs out-of-line, preserving
// exact JSON output and serde data-model events (`serialize_some` / `skip_field`).
mod response_ser {
    use serde::{
        ser::{SerializeSeq, SerializeStruct},
        Serialize, Serializer,
    };

    use super::{
        RealtimeSessionClientSecret, RealtimeSessionCreateResponse,
        RealtimeTranscriptionSessionCreateResponse,
    };

    struct Slot<const S: u8, T>(T);

    impl<const S: u8, T: Serialize> Serialize for Slot<S, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            self.0.serialize(s)
        }
    }

    struct Slice<'a, const S: u8, T>(&'a [T]);

    impl<const S: u8, T: Serialize> Serialize for Slice<'_, S, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            if self.0.is_empty() {
                s.serialize_seq(Some(0))?.end()
            } else {
                let mut seq = s.serialize_seq(Some(self.0.len()))?;
                for item in self.0 {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
        }
    }

    macro_rules! ser_opt {
        ($s:ident, $k:literal, $opt:expr, $wrap:expr) => {
            if let Some(v) = $opt {
                $s.serialize_field($k, &Some($wrap(v)))?;
            } else {
                $s.skip_field($k)?;
            }
        };
    }

    struct ClientSecretSlot<'a, const E: u8, const V: u8>(&'a RealtimeSessionClientSecret);

    impl<const E: u8, const V: u8> Serialize for ClientSecretSlot<'_, E, V> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let RealtimeSessionClientSecret { expires_at, value } = self.0;
            let mut s = serializer.serialize_struct("RealtimeSessionClientSecret", 2)?;
            s.serialize_field("expires_at", &Slot::<E, _>(*expires_at))?;
            s.serialize_field("value", &Slot::<V, _>(value))?;
            s.end()
        }
    }

    impl Serialize for RealtimeSessionClientSecret {
        #[inline]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            ClientSecretSlot::<0, 1>(self).serialize(serializer)
        }
    }

    #[inline(never)]
    fn serialize_realtime_response_full<S: Serializer>(
        resp: &RealtimeSessionCreateResponse,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let RealtimeSessionCreateResponse {
            client_secret,
            r#type,
            audio,
            include,
            instructions,
            max_output_tokens,
            model,
            output_modalities,
            prompt,
            tool_choice,
            tools,
            tracing,
            truncation,
        } = resp;
        let len = 2
            + usize::from(audio.is_some())
            + usize::from(include.is_some())
            + usize::from(instructions.is_some())
            + usize::from(max_output_tokens.is_some())
            + usize::from(model.is_some())
            + usize::from(output_modalities.is_some())
            + usize::from(prompt.is_some())
            + usize::from(tool_choice.is_some())
            + usize::from(tools.is_some())
            + usize::from(tracing.is_some())
            + usize::from(truncation.is_some());
        let mut s = serializer.serialize_struct("RealtimeSessionCreateResponse", len)?;
        s.serialize_field(
            "client_secret",
            &Slot::<6, _>(ClientSecretSlot::<29, 30>(client_secret)),
        )?;
        s.serialize_field("type", &Slot::<7, _>(r#type))?;
        ser_opt!(s, "audio", audio, Slot::<8, _>);
        ser_opt!(s, "include", include.as_deref(), Slice::<9, _>);
        ser_opt!(s, "instructions", instructions.as_deref(), Slot::<10, _>);
        ser_opt!(s, "max_output_tokens", max_output_tokens, Slot::<11, _>);
        ser_opt!(s, "model", model.as_deref(), Slot::<12, _>);
        ser_opt!(
            s,
            "output_modalities",
            output_modalities.as_deref(),
            Slice::<13, _>
        );
        ser_opt!(s, "prompt", prompt, Slot::<14, _>);
        ser_opt!(s, "tool_choice", tool_choice, Slot::<15, _>);
        ser_opt!(s, "tools", tools.as_deref(), Slice::<16, _>);
        ser_opt!(s, "tracing", tracing, Slot::<17, _>);
        ser_opt!(s, "truncation", truncation, Slot::<18, _>);
        s.end()
    }

    impl Serialize for RealtimeSessionCreateResponse {
        #[inline]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let Self {
                client_secret,
                r#type,
                audio,
                include,
                instructions,
                max_output_tokens,
                model,
                output_modalities,
                prompt,
                tool_choice,
                tools,
                tracing,
                truncation,
            } = self;
            if audio.is_some()
                || include.is_some()
                || instructions.is_some()
                || max_output_tokens.is_some()
                || prompt.is_some()
                || tool_choice.is_some()
                || tools.is_some()
                || tracing.is_some()
                || truncation.is_some()
            {
                return serialize_realtime_response_full(self, serializer);
            }
            let len = 2 + usize::from(model.is_some()) + usize::from(output_modalities.is_some());
            let mut s = serializer.serialize_struct("RealtimeSessionCreateResponse", len)?;
            s.serialize_field(
                "client_secret",
                &Slot::<2, _>(ClientSecretSlot::<31, 32>(client_secret)),
            )?;
            s.serialize_field("type", &Slot::<3, _>(r#type))?;
            s.skip_field("audio")?;
            s.skip_field("include")?;
            s.skip_field("instructions")?;
            s.skip_field("max_output_tokens")?;
            ser_opt!(s, "model", model.as_deref(), Slot::<4, _>);
            ser_opt!(
                s,
                "output_modalities",
                output_modalities.as_deref(),
                Slice::<5, _>
            );
            s.skip_field("prompt")?;
            s.skip_field("tool_choice")?;
            s.skip_field("tools")?;
            s.skip_field("tracing")?;
            s.skip_field("truncation")?;
            s.end()
        }
    }

    #[inline(never)]
    fn serialize_transcription_response_full<S: Serializer>(
        resp: &RealtimeTranscriptionSessionCreateResponse,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let RealtimeTranscriptionSessionCreateResponse {
            id,
            object,
            r#type,
            audio,
            expires_at,
            include,
        } = resp;
        let len = 3
            + usize::from(audio.is_some())
            + usize::from(expires_at.is_some())
            + usize::from(include.is_some());
        let mut s =
            serializer.serialize_struct("RealtimeTranscriptionSessionCreateResponse", len)?;
        s.serialize_field("id", &Slot::<19, _>(id.as_str()))?;
        s.serialize_field("object", &Slot::<20, _>(object.as_str()))?;
        s.serialize_field("type", &Slot::<21, _>(r#type))?;
        ser_opt!(s, "audio", audio, Slot::<22, _>);
        ser_opt!(s, "expires_at", *expires_at, Slot::<23, _>);
        ser_opt!(s, "include", include.as_deref(), Slice::<24, _>);
        s.end()
    }

    impl Serialize for RealtimeTranscriptionSessionCreateResponse {
        #[inline(never)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let Self {
                id,
                object,
                r#type,
                audio,
                expires_at,
                include,
            } = self;
            if audio.is_some() || include.is_some() {
                return serialize_transcription_response_full(self, serializer);
            }
            let len = 3 + usize::from(expires_at.is_some());
            let mut s =
                serializer.serialize_struct("RealtimeTranscriptionSessionCreateResponse", len)?;
            s.serialize_field("id", &Slot::<25, _>(id.as_str()))?;
            s.serialize_field("object", &Slot::<26, _>(object.as_str()))?;
            s.serialize_field("type", &Slot::<27, _>(r#type))?;
            s.skip_field("audio")?;
            ser_opt!(s, "expires_at", *expires_at, Slot::<28, _>);
            s.skip_field("include")?;
            s.end()
        }
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeAudioConfigInput {
    pub format: Option<RealtimeAudioFormats>,
    pub noise_reduction: Option<NoiseReduction>,
    pub transcription: Option<AudioTranscription>,
    pub turn_detection: Option<TurnDetection>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeAudioConfigOutput {
    pub format: Option<RealtimeAudioFormats>,
    pub speed: Option<f64>,
    pub voice: Option<Voice>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeAudioConfig {
    pub input: Option<RealtimeAudioConfigInput>,
    pub output: Option<RealtimeAudioConfigOutput>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeTranscriptionSessionAudio {
    pub input: Option<RealtimeAudioConfigInput>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeTranscriptionSessionResponseAudio {
    pub input: Option<RealtimeTranscriptionSessionResponseAudioConfigInput>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeTranscriptionSessionResponseAudioConfigInput {
    pub format: Option<RealtimeAudioFormats>,
    pub noise_reduction: Option<NoiseReduction>,
    pub transcription: Option<AudioTranscription>,
    pub turn_detection: Option<RealtimeTranscriptionSessionTurnDetection>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RealtimeIncludeOption {
    #[serde(rename = "item.input_audio_transcription.logprobs")]
    InputAudioTranscriptionLogprobs,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RealtimeSessionType {
    #[serde(rename = "realtime")]
    Realtime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RealtimeTranscriptionSessionType {
    #[serde(rename = "transcription")]
    Transcription,
}

#[cfg(test)]
mod tests {
    use validator::{Validate, ValidateArgs};

    use super::*;

    #[test]
    fn deserialize_minimal_defaults_and_unknown_keys() {
        let req: RealtimeSessionCreateRequest = serde_json::from_str(
            r#"{"extra":1,"model":"gpt-4o-realtime","type":"realtime","extra2":{"a":[1,2]}}"#,
        )
        .unwrap();
        assert_eq!(req.model.as_deref(), Some("gpt-4o-realtime"));
        assert!(matches!(
            req.output_modalities.as_deref(),
            Some([OutputModality::Audio])
        ));
        assert!(req.audio.is_none());
        assert!(req.instructions.is_none());
        assert!(req.validate().is_ok());
        assert!(req.validate_with_args(()).is_ok());

        let tagged: RealtimeSessionCreateRequest =
            serde_json::from_str(r#"{"type":{"realtime":null},"model":"m"}"#).unwrap();
        assert_eq!(tagged.model.as_deref(), Some("m"));
    }

    #[test]
    fn deserialize_all_optional_fields_before_and_after_required() {
        let body = r#"{
            "instructions":"Be concise.",
            "output_modalities":["text","audio"],
            "audio":{"input":{"format":{"type":"audio/pcm","rate":24000}},"output":{"voice":"alloy","speed":1.1}},
            "include":["item.input_audio_transcription.logprobs"],
            "max_output_tokens":512,
            "prompt":{"id":"p1","version":"1"},
            "tool_choice":"auto",
            "tools":{"type":"function","name":"weather","description":"d","parameters":{"type":"object"}},
            "tracing":"auto",
            "truncation":"disabled",
            "type":"realtime",
            "model":"gpt-4o-realtime",
            "ignored":true
        }"#;
        let req: RealtimeSessionCreateRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.instructions.as_deref(), Some("Be concise."));
        assert_eq!(req.model.as_deref(), Some("gpt-4o-realtime"));
        assert_eq!(req.output_modalities.as_ref().map(Vec::len), Some(2));
        assert!(req.audio.is_some());
        assert_eq!(req.include.as_ref().map(Vec::len), Some(1));
        assert!(matches!(
            req.max_output_tokens,
            Some(MaxOutputTokens::Integer(512))
        ));
        assert_eq!(req.prompt.as_ref().map(|p| p.id.as_str()), Some("p1"));
        assert!(req.tool_choice.is_some());
        assert!(req.tools.is_some());
        assert!(req.tracing.is_some());
        assert!(req.truncation.is_some());

        let explicit_null: RealtimeSessionCreateRequest =
            serde_json::from_str(r#"{"type":"realtime","model":"m","output_modalities":null}"#)
                .unwrap();
        assert!(explicit_null.output_modalities.is_none());
    }

    #[test]
    fn deserialize_rejects_duplicate_and_missing_fields() {
        for (input, expected) in [
            (r#"{"model":"m"}"#, "missing field `type`"),
            (
                r#"{"instructions":"hi","model":"m"}"#,
                "missing field `type`",
            ),
            (
                r#"{"type":"realtime","type":"realtime","model":"m"}"#,
                "duplicate field `type`",
            ),
            (
                r#"{"type":"realtime","model":null,"model":"m"}"#,
                "duplicate field `model`",
            ),
            (
                r#"{"type":"realtime","instructions":"a","type":"realtime","model":"m"}"#,
                "duplicate field `type`",
            ),
            (
                r#"{"model":null,"instructions":"a","model":"m","type":"realtime"}"#,
                "duplicate field `model`",
            ),
            (
                r#"{"type":"realtime","model":"m","instructions":"a","instructions":"b"}"#,
                "duplicate field `instructions`",
            ),
            (
                r#"{"type":"realtime","model":"m","output_modalities":null,"output_modalities":["text"]}"#,
                "duplicate field `output_modalities`",
            ),
        ] {
            let err = serde_json::from_str::<RealtimeSessionCreateRequest>(input)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(expected),
                "input {input} produced {err:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn deserialize_sequence_form_matches_field_order_and_default() {
        let req: RealtimeSessionCreateRequest = serde_json::from_str(
            r#"["realtime",null,null,"hi",128,"m",["text"],null,"auto",null,"auto","auto"]"#,
        )
        .unwrap();
        assert_eq!(req.instructions.as_deref(), Some("hi"));
        assert_eq!(req.model.as_deref(), Some("m"));
        assert!(matches!(
            req.output_modalities.as_deref(),
            Some([OutputModality::Text])
        ));

        let short_err = serde_json::from_str::<RealtimeSessionCreateRequest>(
            r#"["realtime",null,null,"hi",128,"m"]"#,
        )
        .unwrap_err()
        .to_string();
        assert!(short_err.contains("invalid length 7"));
    }

    #[test]
    fn validate_checks_ascii_and_unicode_whitespace() {
        for (model, ok) in [
            (Some("m"), true),
            (Some("  m  "), true),
            (Some("\u{00A0}m"), true),
            (Some(""), false),
            (Some("   \t\n\x0B\x0C\r "), false),
            (Some("\x0B"), false),
            (Some(" \x0B "), false),
            (Some("\x0B\u{00A0}"), false),
            (Some("\u{0085}\u{00A0}\u{2003}"), false),
            (None, false),
        ] {
            let req = RealtimeSessionCreateRequest {
                r#type: RealtimeSessionType::Realtime,
                audio: None,
                include: None,
                instructions: None,
                max_output_tokens: None,
                model: model.map(str::to_owned),
                output_modalities: audio(),
                prompt: None,
                tool_choice: None,
                tools: None,
                tracing: None,
                truncation: None,
            };
            assert_eq!(req.validate().is_ok(), ok, "model={model:?}");
            assert_eq!(req.validate_with_args(()).is_ok(), ok, "model={model:?}");
            if !ok {
                let errs = req.validate().unwrap_err();
                assert!(errs.field_errors().contains_key("__all__"));
            }
        }
        for b in 0u8..=0x7F {
            let buf = [b];
            let s = std::str::from_utf8(&buf).unwrap();
            assert_eq!(
                has_non_whitespace(s),
                !s.trim().is_empty(),
                "byte=0x{b:02x}"
            );
        }
    }

    #[test]
    fn deserialize_in_place_seed_matches_derived_oracle_on_wire_value_and_errors() {
        #[derive(Debug, Deserialize, Serialize)]
        enum DerivedSessionType {
            #[serde(rename = "realtime")]
            Realtime,
        }

        #[serde_with::skip_serializing_none]
        #[derive(Debug, Deserialize, Serialize)]
        struct DerivedRequest {
            #[serde(rename = "type")]
            r#type: DerivedSessionType,
            audio: Option<RealtimeAudioConfig>,
            include: Option<Vec<RealtimeIncludeOption>>,
            instructions: Option<String>,
            max_output_tokens: Option<MaxOutputTokens>,
            model: Option<String>,
            #[serde(default = "audio")]
            output_modalities: Option<Vec<OutputModality>>,
            prompt: Option<ResponsePrompt>,
            tool_choice: Option<RealtimeToolChoiceConfig>,
            tools: Option<RealtimeToolsConfig>,
            tracing: Option<RealtimeTracingConfig>,
            truncation: Option<RealtimeTruncation>,
        }

        let valid_cases = [
            r#"{"type":"realtime","model":"m"}"#,
            r#"{"model":"m","type":"realtime"}"#,
            r#"{"type":{"realtime":null},"model":"m"}"#,
            r#"{"type":"realtime"}"#,
            r#"{"type":"realtime","model":null}"#,
            r#"{"extra":1,"type":"realtime","model":"m","extra2":{"k":[1,true,null]}}"#,
            r#"{"type":"realtime","model":"m","output_modalities":null}"#,
            r#"{"type":"realtime","model":"m","output_modalities":["text"]}"#,
            r#"{"instructions":"hi","audio":null,"include":null,"max_output_tokens":null,"prompt":null,"tool_choice":null,"tools":null,"tracing":null,"truncation":null,"type":"realtime","model":"m"}"#,
            r#"{"instructions":"Be concise.","output_modalities":["text","audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000}},"output":{"voice":"alloy","speed":1.1}},"include":["item.input_audio_transcription.logprobs"],"max_output_tokens":512,"prompt":{"id":"p1","version":"1"},"tool_choice":"auto","tools":{"type":"function","name":"weather","description":"d","parameters":{"type":"object"}},"tracing":"auto","truncation":"disabled","type":"realtime","model":"gpt-4o-realtime","ignored":true}"#,
            r#"["realtime",null,null,"hi",128,"m",["text"],null,"auto",null,"auto","auto"]"#,
            r#"["realtime",null,null,"hi",128,"m",null,null,"auto",null,"auto","auto"]"#,
        ];

        for raw in valid_cases {
            let actual: RealtimeSessionCreateRequest = serde_json::from_str(raw).unwrap();
            let expected: DerivedRequest = serde_json::from_str(raw).unwrap();
            assert_eq!(
                serde_json::to_value(&actual).unwrap(),
                serde_json::to_value(&expected).unwrap(),
                "str parity mismatch for {raw}"
            );

            let val: Value = serde_json::from_str(raw).unwrap();
            let actual_val: RealtimeSessionCreateRequest =
                serde_json::from_value(val.clone()).unwrap();
            let expected_val: DerivedRequest = serde_json::from_value(val).unwrap();
            assert_eq!(
                serde_json::to_value(&actual_val).unwrap(),
                serde_json::to_value(&expected_val).unwrap(),
                "value parity mismatch for {raw}"
            );
        }

        let error_cases = [
            r#"{"model":"m"}"#,
            r#"{"instructions":"a","model":"m"}"#,
            r#"{"type":"other","model":"m"}"#,
            r#"{"type":123,"model":"m"}"#,
            r#"{"type":null,"model":"m"}"#,
            r#"{"type":{},"model":"m"}"#,
            r#"{"type":"realtime","model":123}"#,
            r#"{"type":"realtime","type":"realtime","model":"m"}"#,
            r#"{"type":"realtime","model":"a","model":"b"}"#,
            r#"{"type":"realtime","instructions":"a","type":"realtime"}"#,
            r#"{"type":"realtime","model":"m","instructions":"a","instructions":"b"}"#,
            r#"["realtime",null,null,"hi",128,"m"]"#,
            "123",
            r#""realtime""#,
            "null",
        ];

        for raw in error_cases {
            let actual_err = serde_json::from_str::<RealtimeSessionCreateRequest>(raw).unwrap_err();
            let expected_err = serde_json::from_str::<DerivedRequest>(raw).unwrap_err();
            assert_eq!(
                actual_err.classify(),
                expected_err.classify(),
                "error category mismatch for {raw}: actual={actual_err}, expected={expected_err}"
            );
        }

        for raw in [r#""realtime""#, r#"{"realtime":null}"#] {
            let a: RealtimeSessionType = serde_json::from_str(raw).unwrap();
            let e: DerivedSessionType = serde_json::from_str(raw).unwrap();
            assert_eq!(
                serde_json::to_value(&a).unwrap(),
                serde_json::to_value(&e).unwrap()
            );
        }
        for raw in [r#""other""#, "0", "null", "{}", "[]"] {
            let a = serde_json::from_str::<RealtimeSessionType>(raw).unwrap_err();
            let e = serde_json::from_str::<DerivedSessionType>(raw).unwrap_err();
            assert_eq!(a.classify(), e.classify(), "type err mismatch for {raw}");
        }
    }
}
