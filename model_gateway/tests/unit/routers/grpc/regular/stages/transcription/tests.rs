use std::{collections::HashMap, sync::Arc};

use axum::http::StatusCode;
use bytes::Bytes;
use openai_protocol::model_card::ModelCard;
use smg_worker::identity::basic::Worker;

use super::*;
use crate::routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder};

fn resolve_in(
    registry: &WorkerRegistry,
    model_id: &str,
) -> Option<&'static dyn TranscriptionFamily> {
    let canonical = registry.canonical_model_generation(model_id);
    resolve_family(canonical.as_deref(), model_id)
}

fn audio(file_name: &str, content_type: Option<&str>) -> AudioFile {
    AudioFile {
        bytes: Bytes::from_static(b"RIFFtest"),
        file_name: file_name.to_string(),
        content_type: content_type.map(str::to_string),
    }
}

fn labeled_worker(url: &str, model: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let labels: HashMap<String, String> = labels
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect();
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .labels(labels)
            .build(),
    )
}

#[test]
fn family_registry_resolves_qwen3_asr_by_identifier() {
    assert!(FAMILIES
        .iter()
        .any(|f| f.is_identifier("Qwen/Qwen3-ASR-1.7B")));
    assert!(supported_families().contains("Qwen3-ASR"));
}

#[test]
fn resolves_family_from_model_identity_labels_only() {
    let registry = WorkerRegistry::new();
    registry
        .register(labeled_worker(
            "http://asr:9000",
            "asr-prod",
            &[("model_path", "/models/qwen3_asr_1.7b")],
        ))
        .unwrap();
    registry
        .register(labeled_worker(
            "http://chat:9000",
            "chat-prod",
            &[("description", "distilled from qwen3-asr")],
        ))
        .unwrap();

    assert!(resolve_in(&registry, "Qwen/Qwen3-ASR-1.7B").is_some());
    assert!(resolve_in(&registry, "asr-prod").is_some());
    assert!(resolve_in(&registry, "chat-prod").is_none());
    assert!(resolve_in(&registry, "unknown-model").is_none());
}

#[test]
fn resolve_family_for_unknown_model_reads_only_wildcard_workers() {
    use llm_tokenizer::TokenizerRegistry;
    use openai_protocol::{transcription::TranscriptionRequest, UNKNOWN_MODEL_ID};

    use crate::routers::grpc::{
        context::{RequestType, SharedComponents},
        regular::symphony::template::Templates,
        utils::{chat_utils::canonical_model, ParserResolver},
    };

    let registry = Arc::new(WorkerRegistry::new());
    let wildcard = Arc::new(
        BasicWorkerBuilder::new("http://nemotron-wildcard:9000")
            .label("model_path", "/models/Nemotron-3.5-Transcribe")
            .build(),
    );
    registry.register(wildcard).unwrap();
    registry
        .register(labeled_worker(
            "http://qwen:9000",
            "Qwen/Qwen3-ASR-1.7B",
            &[],
        ))
        .unwrap();

    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry: Arc::clone(&registry),
        parser_resolver: ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });
    let body = TranscriptionRequest {
        model: UNKNOWN_MODEL_ID.to_string(),
        ..Default::default()
    };
    let ctx = RequestType::Transcription {
        request: Arc::new(body),
        audio: Arc::new(audio("clip.wav", Some("audio/wav"))),
    }
    .resolved(None, UNKNOWN_MODEL_ID.to_string(), components);

    let snapshot = canonical_model(&ctx, "test").expect("wildcard lookup succeeds");
    let family = resolve_family(snapshot.as_deref(), UNKNOWN_MODEL_ID).expect("wildcard family");
    assert_eq!(family.name(), FAMILIES[1].name());
}

#[test]
fn parse_response_format_accepts_json_text_rejects_timestamps() {
    assert!(matches!(
        parse_response_format(None).unwrap(),
        TranscriptionResponseFormat::Json
    ));
    assert!(matches!(
        parse_response_format(Some("text")).unwrap(),
        TranscriptionResponseFormat::Text
    ));
    assert_eq!(
        parse_response_format(Some("verbose_json"))
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        parse_response_format(Some("srt")).unwrap_err().status(),
        StatusCode::BAD_REQUEST
    );
}

#[test]
fn audio_format_prefers_content_type_then_extension_then_wav() {
    assert_eq!(audio_format(&audio("a.bin", Some("audio/mpeg"))), "mp3");
    assert_eq!(audio_format(&audio("a.bin", Some("audio/x-wav"))), "wav");
    assert_eq!(audio_format(&audio("clip.MP3", None)), "mp3");
    assert_eq!(
        audio_format(&audio("noext", Some("application/octet-stream"))),
        "wav"
    );
}

#[test]
fn render_sets_json_or_plain_text() {
    assert_eq!(
        render(TranscriptionResponseFormat::Json, "hi".to_string()).status(),
        StatusCode::OK
    );
    assert_eq!(
        render(TranscriptionResponseFormat::Text, "hi".to_string()).status(),
        StatusCode::OK
    );
}
