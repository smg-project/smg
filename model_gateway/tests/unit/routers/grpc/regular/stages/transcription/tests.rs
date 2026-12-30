use std::{collections::HashMap, sync::Arc};

use axum::http::StatusCode;
use bytes::Bytes;
use openai_protocol::model_card::ModelCard;
use smg_worker::identity::basic::{ConnectionMode, Worker};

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
            .connection_mode(ConnectionMode::Grpc)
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

async fn register_local_for_transcription(
    app: &Arc<crate::app_context::AppContext>,
    url: &str,
    mode: ConnectionMode,
    cards: Vec<ModelCard>,
    discovered: &[(&str, &str)],
) -> Arc<dyn Worker> {
    use openai_protocol::worker::{WorkerModels, WorkerSpec};
    use smg_worker::{
        jobs::WorkerJobAsker,
        test_support::labels_of,
        workflow::{CreateLocalWorkerStep, WorkerKind},
    };
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

    use crate::{
        server::http_client,
        workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data},
    };

    let mut spec = WorkerSpec::new(url);
    spec.models = WorkerModels::from(cards);
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(app),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(mode);
    if mode == ConnectionMode::Http {
        data.http_client_handle = Some(Arc::new(http_client()));
    }
    data.discovered_labels = labels_of(discovered);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = Arc::clone(&ctx.data.actual_workers.as_ref().unwrap()[0]);
    app.worker_registry.register(Arc::clone(&worker)).unwrap();
    worker
}

fn transcription_app() -> Arc<crate::app_context::AppContext> {
    use crate::{app_context::testing::app_context_for_tests, config::RouterConfig};

    app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()))
}

#[tokio::test]
async fn resolve_family_ignores_label_filled_model_type_on_multi_model_local_workers() {
    let qwen_labels = &[
        ("model_type", "qwen3_asr"),
        ("model_path", "/models/qwen3_asr_1.7b"),
    ];

    let app = transcription_app();
    let worker = register_local_for_transcription(
        &app,
        "grpc://asr-multi:9000",
        ConnectionMode::Grpc,
        vec![
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
            ModelCard::new("speech-untyped"),
            ModelCard::new("speech-nemotron").with_hf_model_type("nemotron3_5_transcribe"),
            ModelCard::new("qwen3-asr-override").with_hf_model_type("nemotron3_5_transcribe"),
        ],
        qwen_labels,
    )
    .await;
    assert_eq!(
        worker.models()[1].hf_model_type.as_deref(),
        Some("qwen3_asr")
    );
    assert_eq!(
        worker.models()[2].hf_model_type.as_deref(),
        Some("qwen3_asr")
    );
    let reg = &app.worker_registry;
    assert_eq!(
        resolve_family(reg, "Qwen/Qwen3-ASR-1.7B").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
    assert_eq!(
        resolve_family(reg, "nvidia/Nemotron-3.5-Transcribe").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );
    assert!(resolve_family(reg, "speech-untyped").is_none());
    assert_eq!(
        resolve_family(reg, "speech-nemotron").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );
    assert_eq!(
        resolve_family(reg, "qwen3-asr-override").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );

    let rev = transcription_app();
    register_local_for_transcription(
        &rev,
        "grpc://asr-rev:9000",
        ConnectionMode::Grpc,
        vec![
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
        ],
        &[("model_type", "nemotron3_5_transcribe")],
    )
    .await;
    assert_eq!(
        resolve_family(&rev.worker_registry, "Qwen/Qwen3-ASR-1.7B").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );

    for (url, primary) in [
        ("grpc://asr-y1:9000", "Qwen/Qwen3-ASR-1.7B"),
        ("grpc://asr-y2:9000", "chat-primary"),
    ] {
        let app_y = transcription_app();
        register_local_for_transcription(
            &app_y,
            url,
            ConnectionMode::Grpc,
            vec![
                ModelCard::new(primary),
                ModelCard::new("speech-prod").with_hf_model_type("qwen3_asr"),
            ],
            &[],
        )
        .await;
        assert_eq!(
            resolve_family(&app_y.worker_registry, "speech-prod").map(TranscriptionFamily::name),
            Some("Qwen3-ASR")
        );
    }

    let single = transcription_app();
    register_local_for_transcription(
        &single,
        "grpc://asr-single:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("asr-prod")],
        qwen_labels,
    )
    .await;
    assert_eq!(
        resolve_family(&single.worker_registry, "asr-prod").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
}

#[tokio::test]
async fn resolve_family_keeps_label_fallback_for_duplicate_cards_of_one_model() {
    let dup = transcription_app();
    let dup_worker = register_local_for_transcription(
        &dup,
        "grpc://asr-dup:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech"), ModelCard::new("speech")],
        &[("model_path", "/models/qwen3_asr_1.7b")],
    )
    .await;
    assert_eq!(dup_worker.models().len(), 2);
    assert_eq!(
        resolve_family(&dup.worker_registry, "speech").map(TranscriptionFamily::name),
        Some("Qwen3-ASR")
    );
}

#[tokio::test]
async fn resolve_family_consults_only_grpc_regular_workers() {
    let mixed = transcription_app();
    register_local_for_transcription(
        &mixed,
        "http://asr-http:8000",
        ConnectionMode::Http,
        vec![
            ModelCard::new("speech-prod").with_hf_model_type("qwen3_asr"),
            ModelCard::new("speech-http-only").with_hf_model_type("qwen3_asr"),
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
        ],
        &[],
    )
    .await;
    register_local_for_transcription(
        &mixed,
        "grpc://asr-grpc:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-prod")],
        &[("model_path", "/models/nemotron3_5_transcribe")],
    )
    .await;
    assert_eq!(
        resolve_family(&mixed.worker_registry, "speech-prod").map(TranscriptionFamily::name),
        Some("Nemotron-3.5-Transcribe")
    );
    assert!(resolve_family(&mixed.worker_registry, "speech-http-only").is_none());
    assert_eq!(
        resolve_family(&mixed.worker_registry, "Qwen/Qwen3-ASR-1.7B")
            .map(TranscriptionFamily::name),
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
            .connection_mode(ConnectionMode::Grpc)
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
            .connection_mode(ConnectionMode::Grpc)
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
