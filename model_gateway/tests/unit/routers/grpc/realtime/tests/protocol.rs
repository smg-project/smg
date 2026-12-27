use axum::http::StatusCode;
use openai_protocol::realtime_events::TranscriptionUsage;
use serde_json::{json, Value};
use smg_grpc_client::realtime_proto::{CloseReason, ErrorCode, SessionError, TranscriptUsage};
use smg_worker::realtime::{
    NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
    RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_PROTOCOL_VERSION,
};

use super::super::protocol::{
    languages_from_proto, map_close_reason, map_proto_error_code, parse_client_event,
    place_error_from_session_error, serialize_session_event, usage_from_proto,
    validate_against_capabilities, EffectiveSessionConfig, FieldPatch, ParsedClientEvent,
};
use crate::routers::common::realtime_native::{intent_from_query, parse_realtime_ws_intent};

fn sample_caps(rates: &[u32], lang: bool, prompt: bool) -> NativeRealtimeCapabilities {
    let fmts: Vec<_> = rates
        .iter()
        .map(|&hz| RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: hz,
            channels: 1,
        })
        .collect();
    NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: 1,
        max_protocol_version: 1,
        engine: "vllm".to_string(),
        model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        native_input_format: fmts[0],
        supported_input_formats: fmts,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: lang,
        supports_prompt_hint: prompt,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
}

#[test]
fn parses_sdk_session_update_and_rejects_vad_and_unsupported_fields() {
    let raw = json!({
        "type": "session.update",
        "event_id": "evt_1",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm"},
                    "transcription": {"model": "Qwen/Qwen3-ASR-1.7B", "language": "en", "prompt": null},
                    "turn_detection": null,
                    "noise_reduction": null
                }
            }
        }
    })
    .to_string();
    let ParsedClientEvent::SessionUpdate { event_id, patch } = parse_client_event(&raw).unwrap()
    else {
        panic!("expected SessionUpdate");
    };
    assert_eq!(event_id.as_deref(), Some("evt_1"));
    assert_eq!(patch.model.as_deref(), Some("Qwen/Qwen3-ASR-1.7B"));
    assert_eq!(patch.client_sample_rate_hz, Some(24_000));
    assert_eq!(patch.language, FieldPatch::Set("en".to_string()));
    assert_eq!(patch.prompt, FieldPatch::Clear);

    for (vad, expected) in [
        (json!({"type": "server_vad"}), "unsupported_turn_detection"),
        (
            json!({"type": "semantic_vad"}),
            "unsupported_turn_detection",
        ),
        (json!({"type": "future_vad"}), "unsupported_turn_detection"),
        (json!({}), "unsupported_turn_detection"),
    ] {
        let bad = json!({
            "type": "session.update",
            "event_id": "evt_vad",
            "session": {"type": "transcription", "audio": {"input": {"turn_detection": vad}}}
        })
        .to_string();
        let err = parse_client_event(&bad).unwrap_err();
        assert_eq!(err.code, expected);
        assert_eq!(err.event_id.as_deref(), Some("evt_vad"));
    }

    let bad_extra = json!({
        "type": "session.update",
        "event_id": "evt_ext",
        "session": {"type": "transcription", "audio": {"input": {"transcription": {"languages": ["en"]}}}}
    })
    .to_string();
    assert_eq!(
        parse_client_event(&bad_extra).unwrap_err().code,
        "unsupported_parameter"
    );

    let bad_rate = json!({
        "type": "session.update",
        "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 8000}}}}
    })
    .to_string();
    assert_eq!(
        parse_client_event(&bad_rate).unwrap_err().code,
        "unsupported_audio_format"
    );

    let bad_codec = json!({
        "type": "session.update",
        "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcmu"}}}}
    })
    .to_string();
    assert_eq!(
        parse_client_event(&bad_codec).unwrap_err().code,
        "unsupported_audio_format"
    );

    let rt_type = json!({"type": "session.update", "session": {"type": "realtime"}}).to_string();
    assert_eq!(
        parse_client_event(&rt_type).unwrap_err().code,
        "unsupported_session_type"
    );

    let commit_with_final =
        json!({"type": "input_audio_buffer.commit", "final": true, "event_id": "c1"}).to_string();
    assert_eq!(
        parse_client_event(&commit_with_final).unwrap(),
        ParsedClientEvent::AudioCommit {
            event_id: Some("c1".to_string())
        }
    );
}

#[test]
fn session_event_includes_id_object_and_explicit_null_turn_detection() {
    let cfg = EffectiveSessionConfig {
        model: Some("m".to_string()),
        client_sample_rate_hz: 24_000,
        language: Some("en".to_string()),
        prompt: None,
    };
    let rendered: Value =
        serde_json::from_str(&serialize_session_event(true, "sess_123", &cfg)).unwrap();
    assert_eq!(rendered["type"], "session.created");
    assert_eq!(rendered["session"]["id"], "sess_123");
    assert_eq!(
        rendered["session"]["object"],
        "realtime.transcription_session"
    );
    assert_eq!(rendered["session"]["type"], "transcription");
    assert_eq!(
        rendered["session"]["audio"]["input"]["format"]["rate"],
        24_000
    );
    assert!(rendered["session"]["audio"]["input"]
        .as_object()
        .unwrap()
        .contains_key("turn_detection"));
    assert!(rendered["session"]["audio"]["input"]["turn_detection"].is_null());
}

#[test]
fn validates_capabilities_usage_languages_errors_and_intents() {
    let caps_24 = sample_caps(&[24_000], false, false);
    assert!(validate_against_capabilities(&caps_24, 24_000, None, None, None).is_ok());
    assert_eq!(
        validate_against_capabilities(&caps_24, 16_000, None, None, None)
            .unwrap_err()
            .code,
        "unsupported_audio_format"
    );
    assert_eq!(
        validate_against_capabilities(&caps_24, 24_000, Some("en"), None, None)
            .unwrap_err()
            .code,
        "unsupported_parameter"
    );
    assert_eq!(
        validate_against_capabilities(&caps_24, 24_000, None, Some("hi"), None)
            .unwrap_err()
            .code,
        "unsupported_parameter"
    );

    let caps_16 = sample_caps(&[16_000, 24_000], true, true);
    assert!(validate_against_capabilities(&caps_16, 16_000, Some("en"), Some("ctx"), None).is_ok());

    let zero_tokens = TranscriptUsage {
        input_audio_ms: 1_500,
        ..Default::default()
    };
    assert!(matches!(
        usage_from_proto(Some(&zero_tokens), 0),
        TranscriptionUsage::Duration { seconds } if (seconds - 1.5).abs() < 1e-9
    ));
    let with_tokens = TranscriptUsage {
        input_audio_ms: 1_000,
        input_tokens: 12,
        output_tokens: 4,
        total_tokens: 16,
        audio_tokens: 10,
        ..Default::default()
    };
    assert!(matches!(
        usage_from_proto(Some(&with_tokens), 0),
        TranscriptionUsage::Tokens {
            input_tokens: 12,
            output_tokens: 4,
            total_tokens: 16,
            input_token_details: Some(_)
        }
    ));

    assert!(languages_from_proto(None).is_none());
    assert!(languages_from_proto(Some("  ".to_string())).is_none());
    assert_eq!(
        languages_from_proto(Some("en".to_string())).unwrap()[0].code,
        "en"
    );

    let cap_err = SessionError {
        code: ErrorCode::CapacityExhausted as i32,
        message: "full".to_string(),
        fatal: true,
        retryable: true,
        retry_after_ms: Some(1_200),
        utterance_generation: None,
        engine_request_id: String::new(),
    };
    let pe = place_error_from_session_error(&cap_err);
    assert_eq!(pe.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(pe.retry_after_secs(), Some(2));
    assert_eq!(pe.ws_close_code(), 1013);
    assert_eq!(
        map_proto_error_code(ErrorCode::FrameTooLarge as i32).ws_close_code,
        1009
    );
    assert_eq!(map_close_reason(CloseReason::Draining as i32).0, 1012);

    assert_eq!(parse_realtime_ws_intent(None).unwrap(), None);
    assert_eq!(
        parse_realtime_ws_intent(Some("transcription")).unwrap(),
        Some("transcription")
    );
    assert!(parse_realtime_ws_intent(Some("chat")).is_err());
    assert_eq!(
        intent_from_query(Some("a=1&intent=transcription")).unwrap(),
        Some("transcription")
    );
    assert!(intent_from_query(Some("intent=transcription&intent=transcription")).is_err());
}

#[tracing_test::traced_test]
#[test]
fn parsing_audio_append_does_not_log_payload() {
    let secret_b64 = "U0VDUkVUX0FVRElPX1BBWUxPQUQ=";
    let raw = json!({"type": "input_audio_buffer.append", "audio": secret_b64}).to_string();
    let _ = parse_client_event(&raw).unwrap();
    assert!(!logs_contain(secret_b64));
}
