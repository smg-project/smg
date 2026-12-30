use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use axum::http::StatusCode;
use bytes::Bytes;
use openai_protocol::{
    model_card::ModelCard,
    worker::{WorkerModels, WorkerSpec},
};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    test_support::{counting_url_and_metadata_reads, labels_of},
};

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

const QWEN_LABELS: &[(&str, &str)] = &[
    ("model_type", "qwen3_asr"),
    ("model_path", "/models/qwen3_asr_1.7b"),
];
const NEMOTRON_LABELS: &[(&str, &str)] = &[
    ("model_type", "nemotron3_5_transcribe"),
    ("model_path", "/models/nemotron3_5_transcribe"),
];

fn family_name(registry: &WorkerRegistry, model_id: &str) -> Option<&'static str> {
    resolve_family(registry, model_id).map(TranscriptionFamily::name)
}

fn mesh_import_worker(origin: &Arc<dyn Worker>) -> Arc<dyn Worker> {
    let encoded = serde_json::to_vec(&origin.metadata().spec).unwrap();
    let decoded: WorkerSpec = serde_json::from_slice(&encoded).unwrap();
    Arc::new(BasicWorkerBuilder::from_spec(decoded).build())
}

fn worker_with_cards(
    url: &str,
    mode: ConnectionMode,
    cards: Vec<ModelCard>,
    labels: &[(&str, &str)],
) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(mode)
            .models(WorkerModels::from(cards))
            .labels(labels_of(labels))
            .build(),
    )
}

#[test]
fn resolve_family_reads_no_worker_on_request_path() {
    let registry = WorkerRegistry::new();
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    for (url, model, labels) in [
        ("grpc://asr-qwen:9000", "asr-prod", QWEN_LABELS),
        (
            "grpc://asr-nem:9000",
            "nvidia/Nemotron-3.5-Transcribe",
            &[][..],
        ),
        ("grpc://chat:9000", "chat-prod", &[][..]),
    ] {
        let worker = worker_with_cards(
            url,
            ConnectionMode::Grpc,
            vec![ModelCard::new(model)],
            labels,
        );
        let counted = counting_url_and_metadata_reads(
            worker,
            Arc::clone(&url_reads),
            Arc::clone(&metadata_reads),
        );
        registry.register(counted).unwrap();
    }

    url_reads.store(0, Ordering::Relaxed);
    metadata_reads.store(0, Ordering::Relaxed);
    assert_eq!(family_name(&registry, "asr-prod"), Some("Qwen3-ASR"));
    assert_eq!(
        family_name(&registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );
    assert_eq!(family_name(&registry, "chat-prod"), None);
    assert_eq!(
        family_name(&registry, "Qwen/Qwen3-ASR-1.7B"),
        Some("Qwen3-ASR")
    );
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);
    assert_eq!(url_reads.load(Ordering::Relaxed), 0);
}

#[test]
fn resolve_family_matches_main_on_every_main_row() {
    // R1-R3: first card with recognized Nemotron ID (unlabeled, Qwen-labeled, replicas, mesh peer).
    let unlabeled = WorkerRegistry::new();
    unlabeled
        .register(worker_with_cards(
            "grpc://r1-u:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
            &[],
        ))
        .unwrap();
    assert_eq!(
        family_name(&unlabeled, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );

    let r1 = WorkerRegistry::new();
    let w_q = worker_with_cards(
        "grpc://r1-q:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
        QWEN_LABELS,
    );
    r1.register(Arc::clone(&w_q)).unwrap();
    assert_eq!(
        family_name(&r1, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );
    r1.register(worker_with_cards(
        "grpc://r2-u:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
        &[],
    ))
    .unwrap();
    assert_eq!(
        family_name(&r1, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );
    let r3_peer = WorkerRegistry::new();
    r3_peer.register(mesh_import_worker(&w_q)).unwrap();
    assert_eq!(
        family_name(&r3_peer, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );

    // R4-R6: first card neutral ID + declared card hf_model_type, no labels (and mesh peer).
    let r4 = WorkerRegistry::new();
    let w_typed = worker_with_cards(
        "grpc://r4:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-typed").with_hf_model_type("nemotron3_5_transcribe")],
        &[],
    );
    r4.register(Arc::clone(&w_typed)).unwrap();
    assert_eq!(family_name(&r4, "speech-typed"), None);
    let r6_peer = WorkerRegistry::new();
    r6_peer.register(mesh_import_worker(&w_typed)).unwrap();
    assert_eq!(family_name(&r6_peer, "speech-typed"), None);
    r4.register(worker_with_cards(
        "grpc://r5-q:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-typed")],
        QWEN_LABELS,
    ))
    .unwrap();
    assert_eq!(family_name(&r4, "speech-typed"), Some("Qwen3-ASR"));

    // R7-R9: first card neutral ID + labels alone (and alias, replicas, mesh peer).
    let r7 = WorkerRegistry::new();
    let w_lbl = worker_with_cards(
        "grpc://r7:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("asr-prod").with_aliases(vec!["asr-alias".to_string()])],
        QWEN_LABELS,
    );
    r7.register(Arc::clone(&w_lbl)).unwrap();
    assert_eq!(family_name(&r7, "asr-prod"), Some("Qwen3-ASR"));
    assert_eq!(family_name(&r7, "asr-alias"), Some("Qwen3-ASR"));
    r7.register(worker_with_cards(
        "grpc://r8-n:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("asr-prod")],
        NEMOTRON_LABELS,
    ))
    .unwrap();
    assert_eq!(family_name(&r7, "asr-prod"), Some("Qwen3-ASR"));
    let r9_peer = WorkerRegistry::new();
    r9_peer.register(mesh_import_worker(&w_lbl)).unwrap();
    assert_eq!(family_name(&r9_peer, "asr-prod"), Some("Qwen3-ASR"));

    // R10-R18: WorkerModels::Multi (and mesh peer) retains main's exact answer.
    let multi = WorkerRegistry::new();
    let w_multi = worker_with_cards(
        "grpc://r10:9000",
        ConnectionMode::Grpc,
        vec![
            ModelCard::new("asr-primary"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
            ModelCard::new("speech-typed").with_hf_model_type("nemotron3_5_transcribe"),
            ModelCard::new("speech-untyped"),
        ],
        QWEN_LABELS,
    );
    multi.register(Arc::clone(&w_multi)).unwrap();
    let multi_peer = WorkerRegistry::new();
    multi_peer.register(mesh_import_worker(&w_multi)).unwrap();
    for reg in [&multi, &multi_peer] {
        assert_eq!(
            family_name(reg, "nvidia/Nemotron-3.5-Transcribe"),
            Some("Qwen3-ASR")
        );
        assert_eq!(family_name(reg, "speech-typed"), Some("Qwen3-ASR"));
        assert_eq!(family_name(reg, "speech-untyped"), Some("Qwen3-ASR"));
    }

    // M1: mixed HTTP + gRPC keeps main's exact answer in step 1; F0: empty registry resolves ID.
    let mixed = WorkerRegistry::new();
    mixed
        .register(worker_with_cards(
            "http://m1-http:8000",
            ConnectionMode::Http,
            vec![ModelCard::new("speech-mixed")],
            QWEN_LABELS,
        ))
        .unwrap();
    mixed
        .register(worker_with_cards(
            "grpc://m1-grpc:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-mixed")],
            NEMOTRON_LABELS,
        ))
        .unwrap();
    assert_eq!(family_name(&mixed, "speech-mixed"), Some("Qwen3-ASR"));
    assert_eq!(
        family_name(&WorkerRegistry::new(), "Qwen/Qwen3-ASR-1.7B"),
        Some("Qwen3-ASR")
    );
}

#[test]
fn resolve_family_stays_consistent_across_refresh_models_and_publish_again() {
    let registry = WorkerRegistry::new();
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    let worker = counting_url_and_metadata_reads(
        worker_with_cards(
            "grpc://asr-order:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("asr-prod")],
            QWEN_LABELS,
        ),
        Arc::clone(&url_reads),
        Arc::clone(&metadata_reads),
    );
    registry.register(Arc::clone(&worker)).unwrap();

    metadata_reads.store(0, Ordering::Relaxed);
    registry.publish_again();
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);
    assert_eq!(family_name(&registry, "asr-prod"), Some("Qwen3-ASR"));
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);

    assert!(registry.refresh_models(
        &worker,
        vec![ModelCard::new("asr-prod").with_context_length(4096)],
    ));
    metadata_reads.store(0, Ordering::Relaxed);
    assert_eq!(family_name(&registry, "asr-prod"), Some("Qwen3-ASR"));
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);
}

#[test]
fn resolve_family_updates_on_worker_replacement_and_removal() {
    let registry = WorkerRegistry::new();
    registry
        .register(worker_with_cards(
            "grpc://asr-rep:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-prod")],
            QWEN_LABELS,
        ))
        .unwrap();
    assert_eq!(family_name(&registry, "speech-prod"), Some("Qwen3-ASR"));

    registry.register_or_replace(worker_with_cards(
        "grpc://asr-rep:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-prod")],
        NEMOTRON_LABELS,
    ));
    assert_eq!(
        family_name(&registry, "speech-prod"),
        Some("Nemotron-3.5-Transcribe")
    );

    registry.register_or_replace(worker_with_cards(
        "grpc://asr-rep:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-prod")],
        &[],
    ));
    assert_eq!(family_name(&registry, "speech-prod"), None);

    registry
        .register(worker_with_cards(
            "grpc://asr-rem:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
            QWEN_LABELS,
        ))
        .unwrap();
    assert_eq!(
        family_name(&registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );
    registry.remove_by_url("grpc://asr-rem:9000");
    assert_eq!(
        family_name(&registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );

    registry
        .register(worker_with_cards(
            "grpc://asr-rem-neutral:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-only")],
            QWEN_LABELS,
        ))
        .unwrap();
    assert_eq!(family_name(&registry, "speech-only"), Some("Qwen3-ASR"));
    registry.remove_by_url("grpc://asr-rem-neutral:9000");
    assert_eq!(family_name(&registry, "speech-only"), None);
}

#[test]
fn resolve_family_follows_label_change_and_mesh_import() {
    let origin = WorkerRegistry::new();
    let initial = worker_with_cards(
        "grpc://asr-lbl:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-lbl")],
        &[],
    );
    origin.register(Arc::clone(&initial)).unwrap();
    assert_eq!(family_name(&origin, "speech-lbl"), None);

    let relabeled: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::carrying(&initial)
            .labels(labels_of(QWEN_LABELS))
            .build(),
    );
    origin.register_or_replace(Arc::clone(&relabeled));
    assert_eq!(family_name(&origin, "speech-lbl"), Some("Qwen3-ASR"));

    let peer = WorkerRegistry::new();
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    let imported = counting_url_and_metadata_reads(
        mesh_import_worker(&relabeled),
        Arc::clone(&url_reads),
        Arc::clone(&metadata_reads),
    );
    peer.register(imported).unwrap();
    metadata_reads.store(0, Ordering::Relaxed);
    assert_eq!(family_name(&peer, "speech-lbl"), Some("Qwen3-ASR"));
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);

    let moved: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::carrying(&relabeled)
            .labels(labels_of(NEMOTRON_LABELS))
            .build(),
    );
    peer.register_or_replace(mesh_import_worker(&moved));
    assert_eq!(
        family_name(&peer, "speech-lbl"),
        Some("Nemotron-3.5-Transcribe")
    );
}
