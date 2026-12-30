use std::{collections::HashMap, sync::Arc};

use axum::http::StatusCode;
use bytes::Bytes;
use openai_protocol::{
    model_card::ModelCard,
    worker::{WorkerModels, WorkerSpec},
};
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

fn transcription_app() -> Arc<crate::app_context::AppContext> {
    use crate::{app_context::testing::app_context_for_tests, config::RouterConfig};

    app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()))
}

async fn register_local_for_transcription(
    app: &Arc<crate::app_context::AppContext>,
    url: &str,
    cards: Vec<ModelCard>,
    discovered: &[(&str, &str)],
) -> Arc<dyn Worker> {
    use smg_worker::{
        jobs::WorkerJobAsker,
        test_support::labels_of,
        workflow::{CreateLocalWorkerStep, WorkerKind},
    };
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

    use crate::workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data};

    let mut spec = WorkerSpec::new(url);
    spec.models = WorkerModels::from(cards);
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(app),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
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

/// Simulates mesh publication (`worker_sync.rs:691`) and peer import (`registry.rs:4872`):
/// serializes `WorkerSpec` as JSON and rebuilds with `BasicWorkerBuilder::from_spec`.
fn mesh_import_worker(origin: &Arc<dyn Worker>) -> Arc<dyn Worker> {
    let encoded = serde_json::to_vec(&origin.metadata().spec).unwrap();
    let decoded: WorkerSpec = serde_json::from_slice(&encoded).unwrap();
    Arc::new(BasicWorkerBuilder::from_spec(decoded).build())
}

fn family_name(registry: &WorkerRegistry, model_id: &str) -> Option<&'static str> {
    resolve_family(registry, model_id).map(TranscriptionFamily::name)
}

#[tokio::test]
async fn row_a1_first_model_named_id_no_labels() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-a1:9000",
        vec![
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
            ModelCard::new("chat-b"),
        ],
        &[],
    )
    .await;
    assert_eq!(
        family_name(&app.worker_registry, "Qwen/Qwen3-ASR-1.7B"),
        Some("Qwen3-ASR")
    );
}

#[tokio::test]
async fn row_a2_first_model_named_id_with_labels() {
    let same = transcription_app();
    register_local_for_transcription(
        &same,
        "grpc://asr-a2-same:9000",
        vec![
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
            ModelCard::new("chat-b"),
        ],
        NEMOTRON_LABELS,
    )
    .await;
    assert_eq!(
        family_name(&same.worker_registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );

    let earlier = transcription_app();
    register_local_for_transcription(
        &earlier,
        "grpc://asr-a2-earlier:9000",
        vec![
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
            ModelCard::new("chat-b"),
        ],
        QWEN_LABELS,
    )
    .await;
    assert_eq!(
        family_name(&earlier.worker_registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );
}

#[tokio::test]
async fn row_a3_first_model_unnamed_id_with_labels() {
    let single = transcription_app();
    register_local_for_transcription(
        &single,
        "grpc://asr-a3-single:9000",
        vec![ModelCard::new("asr-prod")],
        QWEN_LABELS,
    )
    .await;
    assert_eq!(
        family_name(&single.worker_registry, "asr-prod"),
        Some("Qwen3-ASR")
    );

    let multi = transcription_app();
    register_local_for_transcription(
        &multi,
        "grpc://asr-a3-multi:9000",
        vec![
            ModelCard::new("speech-prod").with_aliases(vec!["speech-alias".to_string()]),
            ModelCard::new("chat"),
        ],
        QWEN_LABELS,
    )
    .await;
    assert_eq!(
        family_name(&multi.worker_registry, "speech-prod"),
        Some("Qwen3-ASR")
    );
    assert_eq!(
        family_name(&multi.worker_registry, "speech-alias"),
        Some("Qwen3-ASR")
    );
}

#[tokio::test]
async fn row_a4_first_model_unnamed_id_no_labels() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-a4:9000",
        vec![ModelCard::new("chat-prod"), ModelCard::new("other")],
        &[("description", "distilled from qwen3-asr")],
    )
    .await;
    assert_eq!(family_name(&app.worker_registry, "chat-prod"), None);
}

#[tokio::test]
async fn row_a5_secondary_model_named_id_no_labels() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-a5:9000",
        vec![
            ModelCard::new("chat-primary"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
        ],
        &[],
    )
    .await;
    assert_eq!(
        family_name(&app.worker_registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );
}

#[tokio::test]
async fn row_a6_secondary_model_named_id_with_other_family_labels() {
    let qwen_primary = transcription_app();
    let worker = register_local_for_transcription(
        &qwen_primary,
        "grpc://asr-a6-qwen:9000",
        vec![
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe")
                .with_aliases(vec!["nem-alias".to_string()]),
        ],
        QWEN_LABELS,
    )
    .await;
    assert_eq!(
        worker.models()[1].hf_model_type.as_deref(),
        Some("qwen3_asr")
    );
    assert_eq!(
        family_name(
            &qwen_primary.worker_registry,
            "nvidia/Nemotron-3.5-Transcribe"
        ),
        Some("Nemotron-3.5-Transcribe")
    );
    assert_eq!(
        family_name(&qwen_primary.worker_registry, "nem-alias"),
        Some("Nemotron-3.5-Transcribe")
    );

    let nem_primary = transcription_app();
    register_local_for_transcription(
        &nem_primary,
        "grpc://asr-a6-nem:9000",
        vec![
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
        ],
        NEMOTRON_LABELS,
    )
    .await;
    assert_eq!(
        family_name(&nem_primary.worker_registry, "Qwen/Qwen3-ASR-1.7B"),
        Some("Qwen3-ASR")
    );
}

#[tokio::test]
async fn row_a7_secondary_model_unnamed_id_no_labels() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-a7:9000",
        vec![ModelCard::new("chat-primary"), ModelCard::new("speech-b")],
        &[],
    )
    .await;
    assert_eq!(family_name(&app.worker_registry, "speech-b"), None);
}

#[tokio::test]
async fn row_a8_secondary_model_unnamed_id_with_labels() {
    let app = transcription_app();
    let worker = register_local_for_transcription(
        &app,
        "grpc://asr-a8:9000",
        vec![
            ModelCard::new("asr-prod"),
            ModelCard::new("speech-b"),
            ModelCard::new("speech-typed").with_hf_model_type("nemotron3_5_transcribe"),
        ],
        QWEN_LABELS,
    )
    .await;
    assert_eq!(
        worker.models()[1].hf_model_type.as_deref(),
        Some("qwen3_asr")
    );
    assert_eq!(
        family_name(&app.worker_registry, "asr-prod"),
        Some("Qwen3-ASR")
    );
    assert_eq!(family_name(&app.worker_registry, "speech-b"), None);
    assert_eq!(family_name(&app.worker_registry, "speech-typed"), None);
}

#[tokio::test]
async fn row_b1_same_unnamed_model_first_on_one_secondary_on_another_both_labeled() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-b1-sec:9000",
        vec![ModelCard::new("asr-prod"), ModelCard::new("speech-prod")],
        QWEN_LABELS,
    )
    .await;
    register_local_for_transcription(
        &app,
        "grpc://asr-b1-first:9000",
        vec![ModelCard::new("speech-prod"), ModelCard::new("chat-b")],
        NEMOTRON_LABELS,
    )
    .await;
    assert_eq!(
        family_name(&app.worker_registry, "speech-prod"),
        Some("Nemotron-3.5-Transcribe")
    );
}

#[tokio::test]
async fn row_b2_same_unnamed_model_first_unlabeled_secondary_labeled() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-b2-sec:9000",
        vec![ModelCard::new("asr-prod"), ModelCard::new("speech-prod")],
        QWEN_LABELS,
    )
    .await;
    register_local_for_transcription(
        &app,
        "grpc://asr-b2-first:9000",
        vec![ModelCard::new("speech-prod")],
        &[],
    )
    .await;
    assert_eq!(family_name(&app.worker_registry, "speech-prod"), None);
}

#[tokio::test]
async fn row_b3_same_named_model_first_unlabeled_secondary_labeled() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-b3-sec:9000",
        vec![
            ModelCard::new("asr-prod"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
        ],
        QWEN_LABELS,
    )
    .await;
    register_local_for_transcription(
        &app,
        "grpc://asr-b3-first:9000",
        vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
        &[],
    )
    .await;
    assert_eq!(
        family_name(&app.worker_registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );
}

#[tokio::test]
async fn row_b4_same_named_model_first_labeled_secondary_unlabeled() {
    let app = transcription_app();
    register_local_for_transcription(
        &app,
        "grpc://asr-b4-sec:9000",
        vec![
            ModelCard::new("asr-prod"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
        ],
        &[],
    )
    .await;
    register_local_for_transcription(
        &app,
        "grpc://asr-b4-first:9000",
        vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
        QWEN_LABELS,
    )
    .await;
    assert_eq!(
        family_name(&app.worker_registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );
}

#[tokio::test]
async fn row_c1_mesh_peer_first_named_id_no_labels() {
    let origin = transcription_app();
    let w = register_local_for_transcription(
        &origin,
        "grpc://asr-c1:9000",
        vec![
            ModelCard::new("Qwen/Qwen3-ASR-1.7B"),
            ModelCard::new("chat-b"),
        ],
        &[],
    )
    .await;
    let peer = WorkerRegistry::new();
    peer.register(mesh_import_worker(&w)).unwrap();
    assert_eq!(
        family_name(&peer, "Qwen/Qwen3-ASR-1.7B"),
        family_name(&origin.worker_registry, "Qwen/Qwen3-ASR-1.7B")
    );
    assert_eq!(family_name(&peer, "Qwen/Qwen3-ASR-1.7B"), Some("Qwen3-ASR"));
}

#[tokio::test]
async fn row_c2_mesh_peer_first_unnamed_id_with_labels() {
    let origin = transcription_app();
    let w = register_local_for_transcription(
        &origin,
        "grpc://asr-c2:9000",
        vec![ModelCard::new("asr-prod"), ModelCard::new("chat-b")],
        QWEN_LABELS,
    )
    .await;
    let peer = WorkerRegistry::new();
    peer.register(mesh_import_worker(&w)).unwrap();
    assert_eq!(
        family_name(&peer, "asr-prod"),
        family_name(&origin.worker_registry, "asr-prod")
    );
    assert_eq!(family_name(&peer, "asr-prod"), Some("Qwen3-ASR"));
}

#[tokio::test]
async fn row_c3_mesh_peer_first_unnamed_id_no_labels() {
    let origin = transcription_app();
    let w = register_local_for_transcription(
        &origin,
        "grpc://asr-c3:9000",
        vec![ModelCard::new("chat-prod"), ModelCard::new("other")],
        &[],
    )
    .await;
    let peer = WorkerRegistry::new();
    peer.register(mesh_import_worker(&w)).unwrap();
    assert_eq!(
        family_name(&peer, "chat-prod"),
        family_name(&origin.worker_registry, "chat-prod")
    );
    assert_eq!(family_name(&peer, "chat-prod"), None);
}

#[tokio::test]
async fn row_c4_mesh_peer_secondary_named_id_with_other_family_labels() {
    let origin = transcription_app();
    let w = register_local_for_transcription(
        &origin,
        "grpc://asr-c4:9000",
        vec![
            ModelCard::new("asr-prod"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
        ],
        QWEN_LABELS,
    )
    .await;
    let peer = WorkerRegistry::new();
    peer.register(mesh_import_worker(&w)).unwrap();
    assert_eq!(
        family_name(&peer, "nvidia/Nemotron-3.5-Transcribe"),
        family_name(&origin.worker_registry, "nvidia/Nemotron-3.5-Transcribe")
    );
    assert_eq!(
        family_name(&peer, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );
}

#[tokio::test]
async fn row_c5_mesh_peer_secondary_unnamed_id_with_labels() {
    let origin = transcription_app();
    let w = register_local_for_transcription(
        &origin,
        "grpc://asr-c5:9000",
        vec![
            ModelCard::new("asr-prod"),
            ModelCard::new("speech-b"),
            ModelCard::new("speech-typed").with_hf_model_type("nemotron3_5_transcribe"),
        ],
        QWEN_LABELS,
    )
    .await;
    let peer = WorkerRegistry::new();
    peer.register(mesh_import_worker(&w)).unwrap();
    for id in ["speech-b", "speech-typed"] {
        assert_eq!(
            family_name(&peer, id),
            family_name(&origin.worker_registry, id)
        );
        assert_eq!(family_name(&peer, id), None);
    }
}

#[tokio::test]
async fn row_c6_mesh_peer_same_model_first_on_one_secondary_on_another() {
    let origin = transcription_app();
    let w_sec = register_local_for_transcription(
        &origin,
        "grpc://asr-c6-sec:9000",
        vec![ModelCard::new("asr-prod"), ModelCard::new("speech-prod")],
        QWEN_LABELS,
    )
    .await;
    let w_first = register_local_for_transcription(
        &origin,
        "grpc://asr-c6-first:9000",
        vec![ModelCard::new("speech-prod"), ModelCard::new("chat-b")],
        NEMOTRON_LABELS,
    )
    .await;
    let peer = WorkerRegistry::new();
    peer.register(mesh_import_worker(&w_sec)).unwrap();
    peer.register(mesh_import_worker(&w_first)).unwrap();
    assert_eq!(
        family_name(&peer, "speech-prod"),
        family_name(&origin.worker_registry, "speech-prod")
    );
    assert_eq!(
        family_name(&peer, "speech-prod"),
        Some("Nemotron-3.5-Transcribe")
    );
}
