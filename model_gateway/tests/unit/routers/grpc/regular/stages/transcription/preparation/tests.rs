use axum::http::StatusCode;
use bytes::Bytes;
use llm_multimodal::{
    registry::{qwen3_asr::transcription::MAX_PROMPT_BYTES, transcription::FAMILIES},
    MediaPartOrder, Modality,
};
use llm_tokenizer::chat_template::ChatTemplateContentFormat;
use serde_json::Value;
use tracing::Level;

use super::*;
use crate::{
    middleware::ReportedRefusal,
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    routers::grpc::{multimodal::PlaceholderTokens, utils::process_content_format_with_order},
};

fn transcription_request() -> TranscriptionRequest {
    TranscriptionRequest {
        model: "Qwen/Qwen3-ASR-1.7B".to_string(),
        ..Default::default()
    }
}

fn wav_file() -> AudioFile {
    AudioFile {
        bytes: Bytes::from_static(b"RIFFtest"),
        file_name: "sample.wav".to_string(),
        content_type: Some("audio/wav".to_string()),
    }
}

fn family() -> &'static dyn TranscriptionFamily {
    FAMILIES[0]
}

#[test]
fn builds_audio_chat_request_with_language_continuation() {
    let mut body = transcription_request();
    body.prompt = Some("domain vocabulary".to_string());
    body.temperature = Some(0.2);
    body.language = Some("en".to_string());

    let chat = build_chat_request(&body, &wav_file(), family()).unwrap();

    assert_eq!(chat.model, body.model);
    assert_eq!(chat.temperature, Some(0.2));
    assert!(chat.continue_final_message);
    assert_eq!(chat.messages.len(), 3);
    match &chat.messages[0] {
        ChatMessage::System {
            content: MessageContent::Text(text),
            ..
        } => assert_eq!(text, "domain vocabulary"),
        other => panic!("expected system prompt, got {other:?}"),
    }
    match &chat.messages[1] {
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } => match &parts[0] {
            ContentPart::InputAudio { input_audio } => {
                assert_eq!(*input_audio.data, "UklGRnRlc3Q=");
                assert_eq!(input_audio.format, "wav");
            }
            other => panic!("expected audio content part, got {other:?}"),
        },
        other => panic!("expected user message, got {other:?}"),
    }
    match &chat.messages[2] {
        ChatMessage::Assistant {
            content: Some(MessageContent::Text(content)),
            ..
        } => assert_eq!(content, "language English<asr_text>"),
        other => panic!("expected assistant continuation, got {other:?}"),
    }
}

#[test]
fn transcription_chat_defaults_to_greedy_whole_file_decoding() {
    let chat = build_chat_request(&transcription_request(), &wav_file(), family()).unwrap();

    assert_eq!(chat.temperature, Some(0.0));
    assert!(!chat.continue_final_message);
    assert!(!chat.stream);
    assert_eq!(chat.n, Some(1));
    assert_eq!(chat.messages.len(), 1);
}

#[test]
fn maps_family_validation_errors_to_gateway_codes() {
    let mut body = transcription_request();
    body.prompt = Some("a".repeat(MAX_PROMPT_BYTES + 1));
    let response = build_chat_request(&body, &wav_file(), family()).unwrap_err();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "asr_prompt_too_long"
    );

    let mut body = transcription_request();
    body.language = Some("klingon".to_string());
    let response = build_chat_request(&body, &wav_file(), family()).unwrap_err();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "unsupported_transcription_language"
    );
}

#[test]
fn an_unsupported_language_is_one_warn_and_marked() {
    let mut body = transcription_request();
    body.language = Some("klingon".to_string());
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let response = build_chat_request(&body, &wav_file(), family()).unwrap_err();

    assert!(response.extensions().get::<ReportedRefusal>().is_some());
    assert_eq!(
        lines.lines(),
        [(
            Level::WARN,
            "unsupported transcription language".to_string()
        )]
    );
}

#[test]
fn the_audio_goes_ahead_of_the_instruction_with_the_template_flags() {
    let mut body = TranscriptionRequest {
        model: "local/nemotron-3.5-transcribe".to_string(),
        ..Default::default()
    };
    body.prompt = Some("domain vocabulary".to_string());
    body.language = Some("en".to_string());
    let claimed = FAMILIES
        .iter()
        .copied()
        .find(|family| family.is_identifier(&body.model))
        .unwrap();

    let chat = build_chat_request(&body, &wav_file(), claimed).unwrap();

    assert!(!chat.continue_final_message);
    assert_eq!(chat.messages.len(), 1);
    match &chat.messages[0] {
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } => match parts.as_slice() {
            // A newline joins the two for a string template, and only an
            // anchor that leads is moved behind the text with one space.
            [ContentPart::InputAudio { .. }, ContentPart::Text { text }] => {
                assert!(text.starts_with("Audio transcription."), "{text}");
            }
            other => panic!("expected the audio then the instruction, got {other:?}"),
        },
        other => panic!("expected user message, got {other:?}"),
    }
    let flags = chat.chat_template_kwargs.unwrap();
    assert_eq!(flags.len(), 1);
    assert_eq!(flags["enable_thinking"], Value::Bool(false));

    let chat = build_chat_request(&transcription_request(), &wav_file(), family()).unwrap();
    match &chat.messages[0] {
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } => assert!(matches!(parts.as_slice(), [ContentPart::InputAudio { .. }])),
        other => panic!("expected user message, got {other:?}"),
    }
    assert!(chat.chat_template_kwargs.is_none());
}

#[test]
fn the_audio_goes_ahead_of_the_instruction_in_the_string_of_the_family() {
    let body = TranscriptionRequest {
        model: "local/nemotron-3.5-transcribe".to_string(),
        ..Default::default()
    };
    let claimed = FAMILIES
        .iter()
        .copied()
        .find(|family| family.is_identifier(&body.model))
        .unwrap();
    let chat = build_chat_request(&body, &wav_file(), claimed).unwrap();
    let mut tokens = PlaceholderTokens::default();
    tokens.insert(Modality::Audio, "<|audio|>".to_string());

    let messages = process_content_format_with_order(
        &chat.messages,
        ChatTemplateContentFormat::String,
        Some(&tokens),
        MediaPartOrder::Authored,
    )
    .unwrap();

    let instruction = claimed.instruction().unwrap();
    assert_eq!(messages[0]["content"], format!("<|audio|>\n{instruction}"));
}

use std::cell::RefCell;

use tokio::sync::oneshot;

type PresenceGate = (oneshot::Sender<()>, oneshot::Receiver<()>);

tokio::task_local! {
    static AFTER_PRESENCE: RefCell<Option<PresenceGate>>;
}

pub(super) async fn after_presence_check() {
    let pair = AFTER_PRESENCE
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten();
    if let Some((entered, release)) = pair {
        let _ = entered.send(());
        let _ = release.await;
    }
}

#[tokio::test]
async fn removing_last_worker_between_presence_check_and_family_lookup_returns_not_found() {
    use std::sync::Arc;

    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer, TokenizerRegistry};
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, RuntimeType, WorkerType},
    };
    use smg_worker::identity::basic::ConnectionMode;

    use crate::routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            backend_client::BasicWorkerBuilder,
            context::{RequestType, SharedComponents},
            regular::symphony::template::Templates,
        },
    };

    const MODEL: &str = "asr-prod";
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9901")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(MODEL))
        .label("model_path", "/models/qwen3_asr_1.7b")
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    let worker_id = worker_registry.register(Arc::new(worker)).unwrap();

    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let tok = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    tokenizer_registry
        .load(MODEL, MODEL, "test", || async move { Ok(tok) })
        .await
        .unwrap();

    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry: Arc::clone(&worker_registry),
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });
    let body = TranscriptionRequest {
        model: MODEL.to_string(),
        ..Default::default()
    };
    let mut ctx = RequestType::Transcription {
        request: Arc::new(body),
        audio: Arc::new(wav_file()),
    }
    .resolved(None, MODEL.to_string(), components);

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let (stage_res, ()) = tokio::join!(
        AFTER_PRESENCE.scope(
            RefCell::new(Some((entered_tx, release_rx))),
            TranscriptionPreparationStage.execute(&mut ctx),
        ),
        async {
            entered_rx
                .await
                .expect("stage reached gate after canonical lookup");
            worker_registry
                .remove(&worker_id)
                .expect("remove last worker");
            release_tx.send(()).expect("release stage");
        }
    );

    let err = stage_res.expect_err("removed model must not succeed");
    assert_eq!(err.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        error::extract_error_code_from_response(&err),
        "model_not_found"
    );
}
