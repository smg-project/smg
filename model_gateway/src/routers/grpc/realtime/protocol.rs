//! OpenAI Realtime GA transcription event parsing, serialization, and error mapping.

use axum::http::StatusCode;
use openai_protocol::{
    realtime_events::{
        RealtimeError, ServerEvent, SessionConfig, TranscriptionError, TranscriptionLanguage,
        TranscriptionTokenInputDetails, TranscriptionUsage,
    },
    realtime_session::{
        AudioTranscription, RealtimeAudioConfigInput, RealtimeAudioFormats,
        RealtimeTranscriptionSessionAudio, RealtimeTranscriptionSessionCreateRequest,
        RealtimeTranscriptionSessionType,
    },
};
use serde::Deserialize;
use serde_json::{Map, Value};
use smg_grpc_client::{
    channel::{credential_refusal, dial_failure_without_peer},
    realtime_proto::{CloseReason, ErrorCode, SessionError, TranscriptUsage},
};
use smg_worker::realtime::{NativeRealtimeCapabilities, RealtimeAudioEncoding};
use tonic::{Code, Status};
use uuid::Uuid;

use super::audio::{DEFAULT_CLIENT_SAMPLE_RATE_HZ, EXPLICIT_NATIVE_SAMPLE_RATE_HZ};
use crate::routers::common::realtime_native::NativeRealtimePlaceError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldPatch<T> {
    Omitted,
    Clear,
    Set(T),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionUpdatePatch {
    pub model: Option<String>,
    pub client_sample_rate_hz: Option<u32>,
    pub language: FieldPatch<String>,
    pub prompt: FieldPatch<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedClientEvent {
    SessionUpdate {
        event_id: Option<String>,
        patch: SessionUpdatePatch,
    },
    AudioAppend {
        event_id: Option<String>,
        audio: String,
    },
    AudioClear {
        event_id: Option<String>,
    },
    AudioCommit {
        event_id: Option<String>,
    },
    Unsupported {
        event_id: Option<String>,
        event_type: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientFrameError {
    pub code: &'static str,
    pub message: String,
    pub param: Option<&'static str>,
    pub event_id: Option<String>,
}

impl ClientFrameError {
    pub fn invalid(
        code: &'static str,
        message: impl Into<String>,
        param: Option<&'static str>,
        event_id: Option<String>,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            param,
            event_id,
        }
    }
}

/// Active client-facing configuration echoed in `session.created` and `session.updated`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveSessionConfig {
    pub model: Option<String>,
    pub client_sample_rate_hz: u32,
    pub language: Option<String>,
    pub prompt: Option<String>,
}

impl Default for EffectiveSessionConfig {
    fn default() -> Self {
        Self {
            model: None,
            client_sample_rate_hz: DEFAULT_CLIENT_SAMPLE_RATE_HZ,
            language: None,
            prompt: None,
        }
    }
}

#[derive(Deserialize)]
struct EventHead {
    #[serde(rename = "type")]
    event_type: Option<String>,
    event_id: Option<String>,
}

#[derive(Deserialize)]
struct AppendFrame {
    audio: String,
    event_id: Option<String>,
}

#[derive(Deserialize)]
struct SimpleEvent {
    event_id: Option<String>,
}

#[must_use]
pub fn new_event_id() -> String {
    format!("evt_{}", Uuid::now_v7().simple())
}

#[must_use]
pub fn new_session_id() -> String {
    format!("sess_{}", Uuid::now_v7().simple())
}

#[must_use]
pub fn new_item_id() -> String {
    format!("item_{}", Uuid::now_v7().simple())
}

/// Parse one inbound WebSocket JSON text frame without logging its audio payload.
pub fn parse_client_event(raw: &str) -> Result<ParsedClientEvent, ClientFrameError> {
    let head: EventHead = serde_json::from_str(raw).map_err(|_| {
        ClientFrameError::invalid(
            "invalid_json",
            "Message must be a valid JSON object",
            None,
            None,
        )
    })?;
    let event_id = head.event_id;
    let Some(event_type) = head.event_type else {
        return Err(ClientFrameError::invalid(
            "missing_required_parameter",
            "Missing required string field 'type'",
            Some("type"),
            event_id,
        ));
    };
    match event_type.as_str() {
        "input_audio_buffer.append" => {
            let frame: AppendFrame = serde_json::from_str(raw).map_err(|_| {
                ClientFrameError::invalid(
                    "invalid_value",
                    "input_audio_buffer.append requires a string 'audio' field",
                    Some("audio"),
                    event_id,
                )
            })?;
            Ok(ParsedClientEvent::AudioAppend {
                event_id: frame.event_id,
                audio: frame.audio,
            })
        }
        "input_audio_buffer.clear" => {
            let frame: SimpleEvent = serde_json::from_str(raw).map_err(|_| {
                ClientFrameError::invalid(
                    "invalid_value",
                    "Invalid input_audio_buffer.clear frame",
                    None,
                    event_id,
                )
            })?;
            Ok(ParsedClientEvent::AudioClear {
                event_id: frame.event_id,
            })
        }
        "input_audio_buffer.commit" => {
            let frame: SimpleEvent = serde_json::from_str(raw).map_err(|_| {
                ClientFrameError::invalid(
                    "invalid_value",
                    "Invalid input_audio_buffer.commit frame",
                    None,
                    event_id,
                )
            })?;
            Ok(ParsedClientEvent::AudioCommit {
                event_id: frame.event_id,
            })
        }
        "session.update" => parse_session_update(raw, event_id),
        _ => Ok(ParsedClientEvent::Unsupported {
            event_id,
            event_type,
        }),
    }
}

fn parse_session_update(
    raw: &str,
    event_id: Option<String>,
) -> Result<ParsedClientEvent, ClientFrameError> {
    let value: Value = serde_json::from_str(raw).map_err(|_| {
        ClientFrameError::invalid(
            "invalid_json",
            "Invalid session.update JSON",
            None,
            event_id.clone(),
        )
    })?;
    let Some(session_val) = value.get("session") else {
        return Err(ClientFrameError::invalid(
            "missing_required_parameter",
            "session.update requires a nested 'session' object",
            Some("session"),
            event_id,
        ));
    };
    let Some(session_obj) = session_val.as_object() else {
        return Err(ClientFrameError::invalid(
            "invalid_type",
            "'session' must be a JSON object",
            Some("session"),
            event_id,
        ));
    };
    match session_obj.get("type").and_then(Value::as_str) {
        Some("transcription") => {}
        Some("realtime") => {
            return Err(ClientFrameError::invalid(
                "unsupported_session_type",
                "Only session.type = 'transcription' is supported on this path",
                Some("session.type"),
                event_id,
            ));
        }
        Some(_) => {
            return Err(ClientFrameError::invalid(
                "invalid_value",
                "session.type must be 'transcription'",
                Some("session.type"),
                event_id,
            ));
        }
        None => {
            return Err(ClientFrameError::invalid(
                "missing_required_parameter",
                "session.type is required and must be 'transcription'",
                Some("session.type"),
                event_id,
            ));
        }
    }

    if let Some(input_obj) = session_obj
        .get("audio")
        .and_then(Value::as_object)
        .and_then(|audio| audio.get("input"))
        .and_then(Value::as_object)
    {
        if input_obj
            .get("turn_detection")
            .is_some_and(|v| !v.is_null())
        {
            return Err(ClientFrameError::invalid(
                "unsupported_turn_detection",
                "Only manual turn detection (turn_detection: null) is supported",
                Some("session.audio.input.turn_detection"),
                event_id,
            ));
        }
        if input_obj
            .get("noise_reduction")
            .is_some_and(|v| !v.is_null())
        {
            return Err(ClientFrameError::invalid(
                "unsupported_parameter",
                "noise_reduction is not supported on native gRPC transcription",
                Some("session.audio.input.noise_reduction"),
                event_id,
            ));
        }
        if let Some(tr_obj) = input_obj.get("transcription").and_then(Value::as_object) {
            for (key, param) in [
                ("languages", "session.audio.input.transcription.languages"),
                ("keywords", "session.audio.input.transcription.keywords"),
                ("delay", "session.audio.input.transcription.delay"),
            ] {
                if tr_obj.get(key).is_some_and(|v| !v.is_null()) {
                    return Err(ClientFrameError::invalid(
                        "unsupported_parameter",
                        format!("'{key}' is not supported on native gRPC transcription"),
                        Some(param),
                        event_id,
                    ));
                }
            }
        }
    }

    let parsed: SessionConfig = serde_json::from_value(session_val.clone()).map_err(|err| {
        ClientFrameError::invalid(
            "invalid_value",
            format!("Invalid session.update payload: {err}"),
            Some("session"),
            event_id.clone(),
        )
    })?;
    let SessionConfig::Transcription(cfg) = parsed else {
        return Err(ClientFrameError::invalid(
            "unsupported_session_type",
            "Only session.type = 'transcription' is supported",
            Some("session.type"),
            event_id,
        ));
    };
    if cfg.include.as_ref().is_some_and(|items| !items.is_empty()) {
        return Err(ClientFrameError::invalid(
            "unsupported_parameter",
            "session.include is not supported on native gRPC transcription",
            Some("session.include"),
            event_id,
        ));
    }
    if cfg.model.is_some() || cfg.language.is_some() || cfg.prompt.is_some() {
        return Err(ClientFrameError::invalid(
            "invalid_value",
            "Configure model, language, and prompt under session.audio.input.transcription",
            Some("session.audio.input.transcription"),
            event_id,
        ));
    }

    let mut patch = SessionUpdatePatch {
        model: None,
        client_sample_rate_hz: None,
        language: FieldPatch::Omitted,
        prompt: FieldPatch::Omitted,
    };
    if let Some(input) = cfg.audio.and_then(|audio| audio.input) {
        if let Some(format) = input.format {
            patch.client_sample_rate_hz = Some(match format {
                RealtimeAudioFormats::Pcm { rate } => {
                    let hz = rate.unwrap_or(DEFAULT_CLIENT_SAMPLE_RATE_HZ);
                    if hz != DEFAULT_CLIENT_SAMPLE_RATE_HZ && hz != EXPLICIT_NATIVE_SAMPLE_RATE_HZ {
                        return Err(ClientFrameError::invalid(
                            "unsupported_audio_format",
                            format!("Unsupported PCM sample rate {hz}; expected 24000 (or explicit 16000 when advertised)"),
                            Some("session.audio.input.format.rate"),
                            event_id,
                        ));
                    }
                    hz
                }
                RealtimeAudioFormats::Pcmu | RealtimeAudioFormats::Pcma => {
                    return Err(ClientFrameError::invalid(
                        "unsupported_audio_format",
                        "Only audio/pcm mono PCM16 input is supported",
                        Some("session.audio.input.format.type"),
                        event_id,
                    ));
                }
            });
        }
        let raw_tr = session_obj
            .get("audio")
            .and_then(Value::as_object)
            .and_then(|a| a.get("input"))
            .and_then(Value::as_object)
            .and_then(|i| i.get("transcription"))
            .and_then(Value::as_object);
        if let Some(tr) = input.transcription {
            if let Some(model) = tr.model {
                let trimmed = model.trim();
                if trimmed.is_empty() {
                    return Err(ClientFrameError::invalid(
                        "invalid_value",
                        "transcription.model must be non-empty",
                        Some("session.audio.input.transcription.model"),
                        event_id,
                    ));
                }
                patch.model = Some(trimmed.to_string());
            }
            patch.language = extract_string_patch(raw_tr, "language", tr.language);
            patch.prompt = extract_string_patch(raw_tr, "prompt", tr.prompt);
        }
    }

    Ok(ParsedClientEvent::SessionUpdate { event_id, patch })
}

fn extract_string_patch(
    raw: Option<&Map<String, Value>>,
    key: &str,
    parsed: Option<String>,
) -> FieldPatch<String> {
    match parsed {
        Some(value) => FieldPatch::Set(value),
        None if raw.is_some_and(|map| map.get(key).is_some_and(Value::is_null)) => {
            FieldPatch::Clear
        }
        None => FieldPatch::Omitted,
    }
}

/// Validate requested client format and optional language/prompt hints against worker capabilities.
pub fn validate_against_capabilities(
    caps: &NativeRealtimeCapabilities,
    client_rate_hz: u32,
    language: Option<&str>,
    prompt: Option<&str>,
    event_id: Option<String>,
) -> Result<(), ClientFrameError> {
    if caps.native_input_format.encoding != RealtimeAudioEncoding::PcmS16le
        || caps.native_input_format.channels != 1
        || caps.native_input_format.sample_rate_hz == 0
    {
        return Err(ClientFrameError::invalid(
            "unsupported_audio_format",
            "Worker does not advertise mono PCM16 native input format",
            Some("session.audio.input.format"),
            event_id,
        ));
    }
    if client_rate_hz == EXPLICIT_NATIVE_SAMPLE_RATE_HZ {
        let advertised = caps.supported_input_formats.iter().any(|fmt| {
            fmt.encoding == RealtimeAudioEncoding::PcmS16le
                && fmt.channels == 1
                && fmt.sample_rate_hz == EXPLICIT_NATIVE_SAMPLE_RATE_HZ
        });
        if !advertised {
            return Err(ClientFrameError::invalid(
                "unsupported_audio_format",
                "Worker does not advertise 16000 Hz PCM16 input; send 24000 Hz",
                Some("session.audio.input.format.rate"),
                event_id,
            ));
        }
    }
    if language.is_some() && !caps.supports_language_hint {
        return Err(ClientFrameError::invalid(
            "unsupported_parameter",
            "Selected worker does not support language hints",
            Some("session.audio.input.transcription.language"),
            event_id,
        ));
    }
    if prompt.is_some() && !caps.supports_prompt_hint {
        return Err(ClientFrameError::invalid(
            "unsupported_parameter",
            "Selected worker does not support prompt hints",
            Some("session.audio.input.transcription.prompt"),
            event_id,
        ));
    }
    Ok(())
}

/// Serialize `session.created` or `session.updated` with `id`, `object`, and `turn_detection: null`.
#[must_use]
pub fn serialize_session_event(
    is_created: bool,
    session_id: &str,
    cfg: &EffectiveSessionConfig,
) -> String {
    let transcription = (cfg.model.is_some() || cfg.language.is_some() || cfg.prompt.is_some())
        .then(|| AudioTranscription {
            language: cfg.language.clone(),
            model: cfg.model.clone(),
            prompt: cfg.prompt.clone(),
        });
    let session = Box::new(SessionConfig::Transcription(Box::new(
        RealtimeTranscriptionSessionCreateRequest {
            r#type: RealtimeTranscriptionSessionType::Transcription,
            audio: Some(RealtimeTranscriptionSessionAudio {
                input: Some(RealtimeAudioConfigInput {
                    format: Some(RealtimeAudioFormats::Pcm {
                        rate: Some(cfg.client_sample_rate_hz),
                    }),
                    noise_reduction: None,
                    transcription,
                    turn_detection: None,
                }),
            }),
            include: None,
            model: None,
            language: None,
            prompt: None,
        },
    )));
    let event = if is_created {
        ServerEvent::SessionCreated {
            event_id: new_event_id(),
            session,
        }
    } else {
        ServerEvent::SessionUpdated {
            event_id: new_event_id(),
            session,
        }
    };
    let Ok(mut value) = serde_json::to_value(&event) else {
        return serialize_server_event(&event);
    };
    if let Some(session_obj) = value.get_mut("session").and_then(Value::as_object_mut) {
        session_obj.insert("id".to_string(), Value::String(session_id.to_string()));
        session_obj.insert(
            "object".to_string(),
            Value::String("realtime.transcription_session".to_string()),
        );
        if let Some(input_obj) = session_obj
            .get_mut("audio")
            .and_then(Value::as_object_mut)
            .and_then(|audio| audio.get_mut("input"))
            .and_then(Value::as_object_mut)
        {
            input_obj.insert("turn_detection".to_string(), Value::Null);
        }
    }
    serde_json::to_string(&value).unwrap_or_else(|_| serialize_server_event(&event))
}

#[must_use]
pub fn serialize_server_event(event: &ServerEvent) -> String {
    serde_json::to_string(event).unwrap_or_else(|_| {
        r#"{"type":"error","event_id":"evt_fallback","error":{"type":"server_error","code":"serialization_error","message":"Failed to serialize server event"}}"#
            .to_string()
    })
}

#[must_use]
pub fn error_event_json(
    error_type: &str,
    code: &str,
    message: impl Into<String>,
    param: Option<&str>,
    event_id: Option<String>,
) -> String {
    serialize_server_event(&ServerEvent::Error {
        event_id: new_event_id(),
        error: RealtimeError {
            message: message.into(),
            r#type: error_type.to_string(),
            code: Some(code.to_string()),
            event_id,
            param: param.map(str::to_string),
        },
    })
}

#[must_use]
pub fn client_error_json(err: ClientFrameError) -> String {
    error_event_json(
        "invalid_request_error",
        err.code,
        err.message,
        err.param,
        err.event_id,
    )
}

#[must_use]
pub fn failed_event_json(item_id: String, error_type: &str, code: &str, message: String) -> String {
    serialize_server_event(&ServerEvent::InputAudioTranscriptionFailed {
        content_index: 0,
        event_id: new_event_id(),
        item_id,
        error: TranscriptionError {
            code: Some(code.to_string()),
            message: Some(message),
            param: None,
            r#type: Some(error_type.to_string()),
        },
    })
}

#[must_use]
pub fn usage_from_proto(usage: Option<&TranscriptUsage>, fallback_ms: u32) -> TranscriptionUsage {
    if let Some(u) = usage {
        if u.input_tokens > 0 || u.output_tokens > 0 || u.total_tokens > 0 {
            let input_token_details =
                (u.audio_tokens > 0).then(|| TranscriptionTokenInputDetails {
                    audio_tokens: Some(u.audio_tokens),
                    text_tokens: Some(u.input_tokens.saturating_sub(u.audio_tokens)),
                });
            return TranscriptionUsage::Tokens {
                input_tokens: u.input_tokens,
                output_tokens: u.output_tokens,
                total_tokens: u.total_tokens,
                input_token_details,
            };
        }
        return TranscriptionUsage::Duration {
            seconds: f64::from(u.input_audio_ms) / 1_000.0,
        };
    }
    TranscriptionUsage::Duration {
        seconds: f64::from(fallback_ms) / 1_000.0,
    }
}

#[must_use]
pub fn languages_from_proto(detected: Option<String>) -> Option<Vec<TranscriptionLanguage>> {
    let code = detected
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    Some(vec![TranscriptionLanguage {
        code: code.to_string(),
    }])
}

#[derive(Debug, Clone, Copy)]
pub struct MappedProtoError {
    pub status: StatusCode,
    pub error_type: &'static str,
    pub code: &'static str,
    pub ws_close_code: u16,
    pub default_retry_after_ms: Option<u32>,
}

#[must_use]
pub fn map_proto_error_code(raw_code: i32) -> MappedProtoError {
    use ErrorCode as E;
    match E::try_from(raw_code).unwrap_or(E::Unspecified) {
        E::EmptyCommit => MappedProtoError {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "input_audio_buffer_commit_empty",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::FrameTooLarge => MappedProtoError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            error_type: "invalid_request_error",
            code: "frame_too_large",
            ws_close_code: 1009,
            default_retry_after_ms: None,
        },
        E::InvalidAudioData => MappedProtoError {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "invalid_audio_data",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::BufferExceeded => MappedProtoError {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "buffer_exceeded",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::UtteranceTooLong => MappedProtoError {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "utterance_too_long",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::UnsupportedAudioFormat => MappedProtoError {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "unsupported_audio_format",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::UnsupportedModel => MappedProtoError {
            status: StatusCode::NOT_FOUND,
            error_type: "invalid_request_error",
            code: "model_not_found",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::Unsupported | E::UnsupportedVersion | E::UnsupportedOperation => MappedProtoError {
            status: StatusCode::NOT_IMPLEMENTED,
            error_type: "invalid_request_error",
            code: "realtime_native_not_supported",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::ContextLengthExceeded => MappedProtoError {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "context_length_exceeded",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::InvalidState | E::StaleGeneration => MappedProtoError {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "invalid_state",
            ws_close_code: 1008,
            default_retry_after_ms: None,
        },
        E::CapacityExhausted => MappedProtoError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            error_type: "server_error",
            code: "capacity_exhausted",
            ws_close_code: 1013,
            default_retry_after_ms: Some(1_000),
        },
        E::Draining => MappedProtoError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            error_type: "server_error",
            code: "worker_draining",
            ws_close_code: 1012,
            default_retry_after_ms: Some(2_000),
        },
        E::WarmingUp | E::NotReady | E::EnginePaused | E::RankUnavailable => MappedProtoError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            error_type: "server_error",
            code: "worker_not_ready",
            ws_close_code: 1013,
            default_retry_after_ms: Some(1_000),
        },
        E::Cancelled => MappedProtoError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            error_type: "server_error",
            code: "transcription_cancelled",
            ws_close_code: 1001,
            default_retry_after_ms: None,
        },
        E::InvalidFrame | E::ProtocolViolation | E::DuplicateOpen | E::NotOpen => {
            MappedProtoError {
                status: StatusCode::BAD_GATEWAY,
                error_type: "server_error",
                code: "upstream_protocol_error",
                ws_close_code: 1011,
                default_retry_after_ms: None,
            }
        }
        E::EngineFailure | E::Internal | E::Unspecified => MappedProtoError {
            status: StatusCode::BAD_GATEWAY,
            error_type: "server_error",
            code: "upstream_error",
            ws_close_code: 1011,
            default_retry_after_ms: None,
        },
    }
}

#[must_use]
pub fn place_error_from_session_error(err: &SessionError) -> NativeRealtimePlaceError {
    let mapped = map_proto_error_code(err.code);
    NativeRealtimePlaceError {
        status: mapped.status,
        code: mapped.code.into(),
        message: if err.message.is_empty() {
            mapped.code.to_string()
        } else {
            err.message.clone()
        },
        retry_after_ms: err.retry_after_ms.or(mapped.default_retry_after_ms),
        retryable: err.retryable,
        failed_worker_id: None,
        raw_response: None,
    }
}

#[must_use]
pub fn place_error_from_pre_open_status(status: &Status) -> NativeRealtimePlaceError {
    if let Some(msg) = credential_refusal(status.code()) {
        return NativeRealtimePlaceError::bad_gateway("upstream_auth_error", msg);
    }
    match status.code() {
        Code::Unavailable => {
            let msg = dial_failure_without_peer(status)
                .unwrap_or("Native Realtime worker is temporarily unavailable");
            NativeRealtimePlaceError::unavailable("upstream_unavailable", msg, Some(1_000), true)
        }
        Code::Unimplemented => NativeRealtimePlaceError::unavailable(
            "realtime_native_not_supported",
            "Worker does not implement native Realtime gRPC service",
            Some(1_000),
            true,
        ),
        Code::DeadlineExceeded => NativeRealtimePlaceError::gateway_timeout(
            "upstream_timeout",
            "Timed out opening native Realtime worker session",
        ),
        Code::DataLoss => NativeRealtimePlaceError::bad_gateway(
            "upstream_protocol_error",
            "Worker returned an invalid Realtime protocol frame",
        ),
        _ => NativeRealtimePlaceError::bad_gateway(
            "upstream_error",
            "Failed to open native Realtime worker session",
        ),
    }
}

#[must_use]
pub fn map_close_reason(raw_reason: i32) -> (u16, &'static str, &'static str) {
    use CloseReason as R;
    match R::try_from(raw_reason).unwrap_or(R::Unspecified) {
        R::ClientRequested | R::ClientHalfClose => (1000, "session_closed", "Session closed"),
        R::ServerShutdown | R::Draining => (
            1012,
            "server_shutting_down",
            "Worker is shutting down or draining",
        ),
        R::IdleTimeout => (
            1000,
            "session_idle_timeout",
            "Session closed due to idle timeout",
        ),
        R::SetupTimeout => (1008, "session_setup_timeout", "Session setup timed out"),
        R::SessionLimitExceeded => (1013, "capacity_exhausted", "Worker session limit exceeded"),
        R::Cancelled => (1001, "session_cancelled", "Session was cancelled"),
        R::ProtocolError => (1011, "upstream_protocol_error", "Worker protocol error"),
        R::EngineError | R::Unspecified => {
            (1011, "upstream_error", "Worker closed session with error")
        }
    }
}

#[must_use]
pub fn is_retryable_pre_open_close(raw_reason: i32) -> (bool, Option<u32>) {
    use CloseReason as R;
    match R::try_from(raw_reason).unwrap_or(R::Unspecified) {
        R::Draining | R::ServerShutdown => (true, Some(2_000)),
        R::SessionLimitExceeded => (true, Some(1_000)),
        _ => (false, None),
    }
}

#[must_use]
pub fn sanitize_status_message(status: &Status) -> &'static str {
    if let Some(msg) = credential_refusal(status.code()) {
        return msg;
    }
    if dial_failure_without_peer(status).is_some() {
        return "Worker connection failed";
    }
    match status.code() {
        Code::DataLoss => "Worker Realtime sequence mismatch or protocol error",
        Code::Unavailable => "Worker connection closed unexpectedly",
        Code::DeadlineExceeded => "Worker Realtime stream timed out",
        _ => "Worker Realtime stream failed",
    }
}

#[must_use]
pub fn http_status_for_grpc_status(status: &Status) -> u16 {
    match status.code() {
        Code::Unavailable => 503,
        Code::DeadlineExceeded => 504,
        Code::DataLoss | Code::Internal => 500,
        _ => 502,
    }
}
