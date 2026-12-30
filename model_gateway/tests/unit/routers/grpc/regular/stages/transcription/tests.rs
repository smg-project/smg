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

const QWEN_LABELS: &[(&str, &str)] = &[
    ("model_type", "qwen3_asr"),
    ("model_path", "/models/qwen3_asr_1.7b"),
];
const NEMOTRON_LABELS: &[(&str, &str)] = &[
    ("model_type", "nemotron3_5_transcribe"),
    ("model_path", "/models/nemotron3_5_transcribe"),
];

fn family_name(registry: &WorkerRegistry, model_id: &str) -> Option<&'static str> {
    let canonical = registry.resolve_model_alias(model_id);
    let id = canonical.as_deref().unwrap_or(model_id);
    resolve_in(registry, id).map(TranscriptionFamily::name)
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

fn register_request_path_fixture(
    registry: &WorkerRegistry,
    url_reads: &Arc<AtomicUsize>,
    metadata_reads: &Arc<AtomicUsize>,
) -> Vec<Arc<dyn Worker>> {
    let mut members = Vec::new();
    for (url, model, labels) in [
        ("grpc://asr-qwen:9000", "asr-prod", QWEN_LABELS),
        (
            "grpc://asr-nem:9000",
            "nvidia/Nemotron-3.5-Transcribe",
            &[][..],
        ),
        (
            "grpc://chat:9000",
            "chat-prod-αβγ",
            &[("model_path", "/models/Llama-3.1-8B-Instruct")][..],
        ),
    ] {
        let worker = worker_with_cards(
            url,
            ConnectionMode::Grpc,
            vec![ModelCard::new(model)],
            labels,
        );
        members.push(Arc::clone(&worker));
        let counted = counting_url_and_metadata_reads(
            worker,
            Arc::clone(url_reads),
            Arc::clone(metadata_reads),
        );
        registry.register(counted).unwrap();
    }
    members
}

#[test]
fn resolve_family_reads_no_worker_on_request_path() {
    let registry = WorkerRegistry::new();
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    register_request_path_fixture(&registry, &url_reads, &metadata_reads);

    url_reads.store(0, Ordering::Relaxed);
    metadata_reads.store(0, Ordering::Relaxed);
    assert_eq!(family_name(&registry, "asr-prod"), Some("Qwen3-ASR"));
    assert_eq!(
        family_name(&registry, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );
    assert_eq!(family_name(&registry, "chat-prod-αβγ"), None);
    assert_eq!(
        family_name(&registry, "Qwen/Qwen3-ASR-1.7B"),
        Some("Qwen3-ASR")
    );
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);
    assert_eq!(url_reads.load(Ordering::Relaxed), 0);
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn resolve_family_and_family_for_members_allocate_nothing() {
    use std::hint::black_box;

    use crate::routers::grpc::testing::bytes_allocated_during;

    let registry = WorkerRegistry::new();
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    let members = register_request_path_fixture(&registry, &url_reads, &metadata_reads);

    let request_bytes = bytes_allocated_during(|| {
        assert_eq!(
            family_name(&registry, black_box("asr-prod")),
            Some("Qwen3-ASR")
        );
        assert_eq!(
            family_name(&registry, black_box("nvidia/Nemotron-3.5-Transcribe")),
            Some("Nemotron-3.5-Transcribe")
        );
        assert_eq!(family_name(&registry, black_box("chat-prod-αβγ")), None);
        assert_eq!(
            family_name(&registry, black_box("Qwen/Qwen3-ASR-1.7B")),
            Some("Qwen3-ASR")
        );
    });
    assert_eq!(request_bytes, 0);

    let publish_bytes = bytes_allocated_during(|| {
        assert_eq!(family_for_members(black_box(&members[2..])), None);
        assert_eq!(family_for_members(black_box(&members[1..])), Some(1));
        assert_eq!(family_for_members(black_box(&members)), Some(0));
    });
    assert_eq!(publish_bytes, 0);
}

#[test]
fn resolve_family_takes_the_lowest_family_across_id_and_workers() {
    // An unlabeled worker with a recognized model ID resolves from the ID.
    let unlabeled = WorkerRegistry::new();
    unlabeled
        .register(worker_with_cards(
            "grpc://asr-u:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
            &[],
        ))
        .unwrap();
    assert_eq!(
        family_name(&unlabeled, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Nemotron-3.5-Transcribe")
    );

    // A Qwen3-ASR label on any replica outranks a Nemotron model ID; replicas and a mesh peer agree.
    let labeled_id = WorkerRegistry::new();
    let qwen_labeled = worker_with_cards(
        "grpc://asr-q:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
        QWEN_LABELS,
    );
    labeled_id.register(Arc::clone(&qwen_labeled)).unwrap();
    assert_eq!(
        family_name(&labeled_id, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );
    labeled_id
        .register(worker_with_cards(
            "grpc://asr-u2:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("nvidia/Nemotron-3.5-Transcribe")],
            &[],
        ))
        .unwrap();
    assert_eq!(
        family_name(&labeled_id, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );
    let peer_labeled = WorkerRegistry::new();
    peer_labeled
        .register(mesh_import_worker(&qwen_labeled))
        .unwrap();
    assert_eq!(
        family_name(&peer_labeled, "nvidia/Nemotron-3.5-Transcribe"),
        Some("Qwen3-ASR")
    );

    // A card's hf_model_type is not consulted; only the primary model ID and identity labels speak.
    let card_typed = WorkerRegistry::new();
    let typed_worker = worker_with_cards(
        "grpc://typed:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-typed").with_hf_model_type("nemotron3_5_transcribe")],
        &[],
    );
    card_typed.register(Arc::clone(&typed_worker)).unwrap();
    assert_eq!(family_name(&card_typed, "speech-typed"), None);
    let peer_typed = WorkerRegistry::new();
    peer_typed
        .register(mesh_import_worker(&typed_worker))
        .unwrap();
    assert_eq!(family_name(&peer_typed, "speech-typed"), None);
    card_typed
        .register(worker_with_cards(
            "grpc://typed-q:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-typed")],
            QWEN_LABELS,
        ))
        .unwrap();
    assert_eq!(family_name(&card_typed, "speech-typed"), Some("Qwen3-ASR"));

    // Identity labels resolve a neutral model ID and its alias, taking the lowest family index
    // regardless of worker registration order.
    let reversed = WorkerRegistry::new();
    reversed
        .register(worker_with_cards(
            "grpc://order-nem:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-order")],
            NEMOTRON_LABELS,
        ))
        .unwrap();
    assert_eq!(
        family_name(&reversed, "speech-order"),
        Some("Nemotron-3.5-Transcribe")
    );
    let qwen_second = worker_with_cards(
        "grpc://order-qwen:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("speech-order").with_aliases(vec!["speech-alias".to_string()])],
        QWEN_LABELS,
    );
    reversed.register(Arc::clone(&qwen_second)).unwrap();
    assert_eq!(family_name(&reversed, "speech-order"), Some("Qwen3-ASR"));
    assert_eq!(family_name(&reversed, "speech-alias"), Some("Qwen3-ASR"));
    let peer_qwen = WorkerRegistry::new();
    peer_qwen
        .register(mesh_import_worker(&qwen_second))
        .unwrap();
    assert_eq!(family_name(&peer_qwen, "speech-order"), Some("Qwen3-ASR"));

    // An unlabeled worker with a recognized primary ID resolves both a neutral alias and a neutral
    // secondary card via metadata.model_id().
    let primary_id = WorkerRegistry::new();
    let unlabeled_primary = worker_with_cards(
        "grpc://primary-id:9000",
        ConnectionMode::Grpc,
        vec![
            ModelCard::new("Qwen/Qwen3-ASR-1.7B")
                .with_aliases(vec!["asr-primary-alias".to_string()]),
            ModelCard::new("speech-secondary"),
        ],
        &[],
    );
    primary_id.register(Arc::clone(&unlabeled_primary)).unwrap();
    let peer_primary_id = WorkerRegistry::new();
    peer_primary_id
        .register(mesh_import_worker(&unlabeled_primary))
        .unwrap();
    for reg in [&primary_id, &peer_primary_id] {
        assert_eq!(family_name(reg, "asr-primary-alias"), Some("Qwen3-ASR"));
        assert_eq!(family_name(reg, "speech-secondary"), Some("Qwen3-ASR"));
    }

    // Production canonicalizes an alias before calling `resolve_family`, so a Qwen-named alias for
    // a Nemotron-labeled model resolves from the canonical model's labels, not the alias string.
    let cross_alias = WorkerRegistry::new();
    cross_alias
        .register(worker_with_cards(
            "grpc://cross-alias:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-y").with_aliases(vec!["qwen3-asr-alias".to_string()])],
            NEMOTRON_LABELS,
        ))
        .unwrap();
    assert_eq!(
        family_name(&cross_alias, "qwen3-asr-alias"),
        Some("Nemotron-3.5-Transcribe")
    );

    // A Qwen3-ASR label on a multi-card worker with a neutral primary outranks a recognized
    // Nemotron secondary card locally and after mesh import.
    let labeled_multi = WorkerRegistry::new();
    let multi_worker = worker_with_cards(
        "grpc://labeled-multi:9000",
        ConnectionMode::Grpc,
        vec![
            ModelCard::new("asr-primary"),
            ModelCard::new("nvidia/Nemotron-3.5-Transcribe"),
        ],
        QWEN_LABELS,
    );
    labeled_multi.register(Arc::clone(&multi_worker)).unwrap();
    let peer_labeled_multi = WorkerRegistry::new();
    peer_labeled_multi
        .register(mesh_import_worker(&multi_worker))
        .unwrap();
    for reg in [&labeled_multi, &peer_labeled_multi] {
        assert_eq!(
            family_name(reg, "nvidia/Nemotron-3.5-Transcribe"),
            Some("Qwen3-ASR")
        );
    }

    // All members of a model generation participate regardless of transport, and an empty registry
    // still resolves recognized family IDs.
    let mixed = WorkerRegistry::new();
    mixed
        .register(worker_with_cards(
            "grpc://mixed-grpc:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-mixed")],
            NEMOTRON_LABELS,
        ))
        .unwrap();
    mixed
        .register(worker_with_cards(
            "http://mixed-http:8000",
            ConnectionMode::Http,
            vec![ModelCard::new("speech-mixed")],
            QWEN_LABELS,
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
    use smg_worker::registry::{
        Generation, PublishedModelAlias, RoutingSnapshot, WorkerRegistry as RawRegistry,
    };

    use crate::routers::common::snapshot::ModelWorkerSnapshot;

    #[derive(Debug)]
    struct WithoutOfModel(ModelWorkerSnapshot);

    impl Generation for WithoutOfModel {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            Self(ModelWorkerSnapshot::of(members))
        }

        fn of_fleet(
            members: &Arc<[Arc<dyn Worker>]>,
            aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
        ) -> Option<Self> {
            ModelWorkerSnapshot::of_fleet(members, aliases).map(Self)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            self.0.members()
        }
    }

    let registry = WorkerRegistry::new();
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    let counted = counting_url_and_metadata_reads(
        worker_with_cards(
            "grpc://asr-counted:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("asr-counted")],
            QWEN_LABELS,
        ),
        Arc::clone(&url_reads),
        Arc::clone(&metadata_reads),
    );
    registry.register(counted).unwrap();

    metadata_reads.store(0, Ordering::Relaxed);
    registry.publish_again();
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);
    assert_eq!(family_name(&registry, "asr-counted"), Some("Qwen3-ASR"));
    assert_eq!(metadata_reads.load(Ordering::Relaxed), 0);

    // Use a real BasicWorker so set_models installs the refreshed card instead of a wrapper no-op,
    // and verify that refreshing a model catalog adds no worker pass or label read beyond routing
    // and fleet snapshot rebuilds while preserving both Some and None transcription families.
    let real = worker_with_cards(
        "grpc://asr-refresh:9000",
        ConnectionMode::Grpc,
        vec![ModelCard::new("asr-refresh")],
        QWEN_LABELS,
    );
    registry.register(Arc::clone(&real)).unwrap();
    assert!(registry.refresh_models(
        &real,
        vec![ModelCard::new("asr-refresh").with_context_length(4096)],
    ));
    assert_eq!(real.models()[0].context_length, Some(4096));
    assert_eq!(family_name(&registry, "asr-refresh"), Some("Qwen3-ASR"));

    let refresh_reg = WorkerRegistry::new();
    let baseline_reg = RawRegistry::<WithoutOfModel>::new();
    let ref_url = Arc::new(AtomicUsize::new(0));
    let ref_meta = Arc::new(AtomicUsize::new(0));
    let base_url = Arc::new(AtomicUsize::new(0));
    let base_meta = Arc::new(AtomicUsize::new(0));
    let mut counted_replicas = Vec::new();
    for i in 0..4 {
        let make = || {
            worker_with_cards(
                &format!("grpc://chat-rep-{i}:9000"),
                ConnectionMode::Grpc,
                vec![ModelCard::new("llama-3.1-8b-instruct")],
                &[
                    ("model_path", "/models/meta-llama/Llama-3.1-8B-Instruct"),
                    ("model_type", "llama"),
                ],
            )
        };
        let rep =
            counting_url_and_metadata_reads(make(), Arc::clone(&ref_url), Arc::clone(&ref_meta));
        refresh_reg.register(Arc::clone(&rep)).unwrap();
        counted_replicas.push(rep);
        baseline_reg
            .register(counting_url_and_metadata_reads(
                make(),
                Arc::clone(&base_url),
                Arc::clone(&base_meta),
            ))
            .unwrap();
    }
    let ext = worker_with_cards(
        "http://ext-refresh:8000",
        ConnectionMode::Http,
        vec![ModelCard::new("llama-3.1-8b-instruct")],
        &[],
    );
    let base_ext = worker_with_cards(
        "http://ext-refresh:8000",
        ConnectionMode::Http,
        vec![ModelCard::new("llama-3.1-8b-instruct")],
        &[],
    );
    refresh_reg.register(Arc::clone(&ext)).unwrap();
    baseline_reg.register(Arc::clone(&base_ext)).unwrap();

    let members: Arc<[Arc<dyn Worker>]> = counted_replicas
        .iter()
        .cloned()
        .chain(std::iter::once(Arc::clone(&ext)))
        .collect::<Vec<_>>()
        .into();
    let current = refresh_reg
        .model_generation("llama-3.1-8b-instruct")
        .unwrap();
    ref_meta.store(0, Ordering::Relaxed);
    drop(RoutingSnapshot::of(Arc::clone(&members)));
    let routing_of_reads = ref_meta.load(Ordering::Relaxed);
    ref_meta.store(0, Ordering::Relaxed);
    let refreshed = current.refreshed_model("llama-3.1-8b-instruct").unwrap();
    assert_eq!(ref_meta.load(Ordering::Relaxed), routing_of_reads);
    assert_eq!(refreshed.transcription_family(), None);

    let updated = vec![ModelCard::new("llama-3.1-8b-instruct").with_context_length(8192)];
    base_meta.store(0, Ordering::Relaxed);
    assert!(baseline_reg.refresh_models(&base_ext, updated.clone()));
    let baseline_reads = base_meta.load(Ordering::Relaxed);

    ref_meta.store(0, Ordering::Relaxed);
    assert!(refresh_reg.refresh_models(&ext, updated));
    let refresh_reads = ref_meta.load(Ordering::Relaxed);
    assert_eq!(ext.models()[0].context_length, Some(8192));
    assert_eq!(family_name(&refresh_reg, "llama-3.1-8b-instruct"), None);
    assert_eq!(refresh_reads, baseline_reads);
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

    // Removing one replica from a mixed pair recomputes the snapshot over the surviving replica.
    registry
        .register(worker_with_cards(
            "grpc://shrink-nem:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-shrink")],
            NEMOTRON_LABELS,
        ))
        .unwrap();
    registry
        .register(worker_with_cards(
            "grpc://shrink-qwen:9000",
            ConnectionMode::Grpc,
            vec![ModelCard::new("speech-shrink")],
            QWEN_LABELS,
        ))
        .unwrap();
    assert_eq!(family_name(&registry, "speech-shrink"), Some("Qwen3-ASR"));
    registry.remove_by_url("grpc://shrink-qwen:9000");
    assert_eq!(
        family_name(&registry, "speech-shrink"),
        Some("Nemotron-3.5-Transcribe")
    );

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
