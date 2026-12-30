use std::{collections::HashMap, sync::Arc};

use axum::http::StatusCode;
use bytes::Bytes;
use openai_protocol::model_card::ModelCard;
use smg_worker::identity::basic::Worker;

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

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

    assert!(resolve_family(&registry, "Qwen/Qwen3-ASR-1.7B").is_some());
    assert!(resolve_family(&registry, "asr-prod").is_some());
    assert!(resolve_family(&registry, "chat-prod").is_none());
    assert!(resolve_family(&registry, "unknown-model").is_none());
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

#[test]
fn resolve_family_uses_each_cards_own_identity_on_multi_model_workers() {
    use openai_protocol::worker::WorkerModels;

    let with_labels =
        |url: &str, cards: Vec<ModelCard>, labels: &[(&str, &str)]| -> Arc<dyn Worker> {
            let labels: HashMap<String, String> = labels
                .iter()
                .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
                .collect();
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(WorkerModels::from(cards))
                    .labels(labels)
                    .build(),
            )
        };
    let qwen_label = &[("model_path", "/models/qwen3_asr_1.7b")];

    // X: secondary card of another family (stated hf_model_type) beats primary, labels, and id.
    let case_x = WorkerRegistry::new();
    case_x
        .register(with_labels(
            "grpc://asr-x:9000",
            vec![
                ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
                ModelCard::new("speech-nemotron").with_hf_model_type("nemotron3_5_transcribe"),
                ModelCard::new("qwen3-asr-aliased-nemotron")
                    .with_hf_model_type("nemotron3_5_transcribe"),
            ],
            qwen_label,
        ))
        .unwrap();
    assert_eq!(
        resolve_family(&case_x, "speech-nemotron").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );
    assert_eq!(
        resolve_family(&case_x, "qwen3-asr-aliased-nemotron").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );

    // Y: secondary card of the same family with stated type and no worker labels.
    let case_y_same = WorkerRegistry::new();
    case_y_same
        .register(with_labels(
            "grpc://asr-y1:9000",
            vec![
                ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
                ModelCard::new("speech-prod").with_hf_model_type("qwen3_asr"),
            ],
            &[],
        ))
        .unwrap();
    assert_eq!(
        resolve_family(&case_y_same, "speech-prod").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
    let case_y_other_primary = WorkerRegistry::new();
    case_y_other_primary
        .register(with_labels(
            "grpc://asr-y2:9000",
            vec![
                ModelCard::new("chat-primary"),
                ModelCard::new("speech-prod").with_hf_model_type("qwen3_asr"),
            ],
            &[],
        ))
        .unwrap();
    assert_eq!(
        resolve_family(&case_y_other_primary, "speech-prod").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );

    // Z: secondary card whose ID names another family beats primary and labels.
    let case_z = WorkerRegistry::new();
    case_z
        .register(with_labels(
            "grpc://asr-z:9000",
            vec![
                ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
                ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
            ],
            qwen_label,
        ))
        .unwrap();
    assert_eq!(
        resolve_family(&case_z, "nvidia/Nemotron-3.5-Transcribe").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );
    assert_eq!(
        resolve_family(&case_z, "Qwen/Qwen3-ASR-1.7B").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );

    // Refused: untyped secondary with non-identifying ID never inherits primary or labels.
    let refused = WorkerRegistry::new();
    refused
        .register(with_labels(
            "grpc://asr-refused:9000",
            vec![
                ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
                ModelCard::new("speech-untyped"),
                ModelCard::new("chat-secondary").with_hf_model_type("llama"),
            ],
            qwen_label,
        ))
        .unwrap();
    assert!(resolve_family(&refused, "speech-untyped").is_none());
    assert!(resolve_family(&refused, "chat-secondary").is_none());

    // Single-card worker still uses its labels and primary ID.
    let single = WorkerRegistry::new();
    single
        .register(labeled_worker(
            "grpc://asr-single:9000",
            "asr-prod",
            qwen_label,
        ))
        .unwrap();
    assert_eq!(
        resolve_family(&single, "asr-prod").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
}

#[test]
fn resolve_family_reads_precomputed_snapshot_without_scanning_workers_and_updates_on_change() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use openai_protocol::worker::WorkerModels;
    use smg_worker::test_support::counting_url_and_metadata_reads;

    let registry = WorkerRegistry::new();
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://asr-counted:9000")
            .models(WorkerModels::from(vec![
                ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
                ModelCard::new("speech-prod").with_hf_model_type("qwen3_asr"),
            ]))
            .build(),
    );
    let counted = counting_url_and_metadata_reads(
        Arc::clone(&worker),
        Arc::clone(&url_reads),
        Arc::clone(&metadata_reads),
    );
    registry.register(counted).unwrap();

    metadata_reads.store(0, Ordering::Relaxed);
    assert_eq!(
        resolve_family(&registry, "speech-prod").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);

    registry.publish_again();
    assert_eq!(
        resolve_family(&registry, "speech-prod").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://asr-counted:9000")
            .models(WorkerModels::from(vec![
                ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
                ModelCard::new("speech-prod").with_hf_model_type("nemotron3_5_transcribe"),
            ]))
            .build(),
    );
    let id = registry.register_or_replace(Arc::clone(&replacement));
    assert_eq!(
        resolve_family(&registry, "speech-prod").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );

    assert!(registry.refresh_models(
        &replacement,
        vec![
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
            ModelCard::new("speech-prod").with_hf_model_type("qwen3_asr"),
        ],
    ));
    assert_eq!(
        resolve_family(&registry, "speech-prod").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );

    registry.remove(&id).unwrap();
    assert!(resolve_family(&registry, "speech-prod").is_none());
    assert_eq!(
        resolve_family(&registry, "Qwen/Qwen3-ASR-1.7B").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
}
