//! Use the same gRPC modality matrix in preparation, worker selection and assembly.
//! Preparation checks declared parts against the model's pool. Selection checks the chosen
//! runtime before request building, and assembly rechecks it as a safeguard.

use std::{collections::HashMap, sync::Arc};

use anyhow::Result;
use axum::response::Response;
use llm_multimodal::{EncoderInputFormat, Modality};
use smg_grand_central::engine::MediaCounts;
use smg_worker::identity::basic::{
    RuntimeType, Worker, WorkerType, MOONCAKE_CONNECTOR, NIXL_CONNECTOR,
};
#[cfg(test)]
use smg_worker::labels::SUPPORTS_VISION_LABEL;
pub(crate) use smg_worker::labels::{
    decode_takes_media_identity, worker_language_model_only, worker_takes_stripped_refs_side,
};

use super::{
    encoder_budget::encoder_budget_over,
    item_limits::{item_limits_over, EngineItemLimit},
    plan::MediaPlan,
    refs::worker_accepts_media_refs,
    MultimodalIntermediate,
};
use crate::routers::{
    common::{kv_transfer::mints_kv_engine_id, snapshot::WorkerRegistry},
    error,
};

/// Worker labels, connection modes and engines are fixed at construction. Each membership
/// snapshot computes these facts on first use. Later reads reuse them without scanning
/// workers (see [`ModelWorkerSnapshot::media`]).
///
/// [`ModelWorkerSnapshot::media`]: crate::routers::common::snapshot::ModelWorkerSnapshot::media
#[derive(Debug)]
pub(crate) struct MediaFacts {
    /// The smallest encoder budget a worker advertises.
    pub(super) encoder_budget: Option<usize>,
    /// Per modality, the smallest item limit a worker advertises.
    pub(super) item_limits: HashMap<Modality, EngineItemLimit>,
    language_model_only: WithoutEncoder,
    /// The engines of the gRPC-pipeline workers, sorted, each once.
    pipeline_engines: Vec<RuntimeType>,
    /// At least one gRPC-pipeline worker processes media references itself.
    pipeline_takes_refs: bool,
}

/// A role is language-model-only if it has registered workers and all say `supports_vision=false`.
/// A missing label counts as capable. Check only the first role to receive pixels, since
/// other roles may lack encoders. Use regular workers for regular routing, prefill for
/// prefill/decode pairs and encode for encode/prefill/decode fleets.
/// Decode never receives pixels first. Selection checks it separately when it must run the
/// encoder itself, as for multiple samples.
#[derive(Clone, Copy, Debug)]
struct WithoutEncoder {
    regular: bool,
    prefill: bool,
    encode: bool,
}

impl WithoutEncoder {
    fn read(workers: &[Arc<dyn Worker>]) -> Self {
        let all = |role: WorkerType| {
            let mut of_the_role = workers
                .iter()
                .filter(|worker| *worker.worker_type() == role)
                .peekable();
            of_the_role.peek().is_some()
                && of_the_role.all(|worker| worker_language_model_only(worker.as_ref()))
        };
        Self {
            regular: all(WorkerType::Regular),
            prefill: all(WorkerType::Prefill),
            encode: all(WorkerType::Encode),
        }
    }

    fn of(self, role: WorkerType) -> bool {
        match role {
            WorkerType::Regular => self.regular,
            WorkerType::Prefill => self.prefill,
            WorkerType::Encode => self.encode,
            WorkerType::Decode => false,
        }
    }
}

fn read_media_facts(workers: &[Arc<dyn Worker>]) -> MediaFacts {
    let pool = || {
        workers
            .iter()
            .filter(|worker| worker.connection_mode().uses_grpc_pipeline())
    };
    let mut pipeline_engines: Vec<RuntimeType> = pool()
        .map(|worker| worker.metadata().spec.runtime_type)
        .collect();
    pipeline_engines.sort_by_key(|runtime| runtime.as_str());
    pipeline_engines.dedup();
    MediaFacts {
        encoder_budget: encoder_budget_over(workers),
        item_limits: item_limits_over(workers),
        language_model_only: WithoutEncoder::read(workers),
        pipeline_engines,
        pipeline_takes_refs: pool().any(|worker| worker_accepts_media_refs(worker.as_ref())),
    }
}

/// Read the model generation's [`MediaFacts`]. An unserved model uses an empty membership.
pub(super) fn media_facts<T>(
    registry: &WorkerRegistry,
    model_id: &str,
    read: impl FnOnce(&MediaFacts) -> T,
) -> T {
    match registry.canonical_model_generation(model_id) {
        Some(snapshot) => read(snapshot.media(read_media_facts)),
        None => read(&read_media_facts(&[])),
    }
}

/// Pass the prefill worker. For single-sample vLLM reference requests, this must match
/// `sequential_pd::solicits_identity`. Dispatch requests media identity on NIXL and on
/// Mooncake with a minted engine ID (`mints_kv_engine_id` checks without warning).
/// No other connector qualifies. Lenient pairing allows a prefill without a connector,
/// but the stripped decode side needs that identity ([`decode_takes_media_identity`])
/// and refuses the request without it.
pub(crate) fn prefill_returns_media_identity(worker: &dyn Worker) -> bool {
    let spec = &worker.metadata().spec;
    spec.runtime_type == RuntimeType::Vllm
        && match spec.kv_connector.as_deref() {
            Some(NIXL_CONNECTOR) => true,
            Some(MOONCAKE_CONNECTOR) => mints_kv_engine_id(worker),
            _ => false,
        }
}

/// [`WithoutEncoder`] treats empty and mixed pools for this role as capable, even if the
/// vision workers are unhealthy. For pixel requests, selection enforces [`request_needs_vision`]
/// and refuses if no candidate has an encoder. When a pair's prefill workers are down,
/// selection returns the same `no_available_workers` 503 as for text.
fn model_workers_language_model_only(
    registry: &WorkerRegistry,
    model_id: &str,
    pixels_go_to: WorkerType,
) -> bool {
    media_facts(registry, model_id, |facts| {
        facts.language_model_only.of(pixels_go_to)
    })
}

fn pixel_modalities(plan: &MediaPlan) -> Vec<Modality> {
    plan.modalities()
        .iter()
        .copied()
        .filter(|modality| is_pixel_modality(*modality))
        .collect()
}

/// Check declared parts before fetching, decoding or preprocessing media. Empty plans pass.
/// Set `pixels_go_to` to the first role that receives pixels (see `WithoutEncoder`).
/// For images or video sent to a language-model-only role, return the public API's 400
/// before checking the matrix. Name only the pixel modalities, even in a mixed request.
/// With zero encoder cache, vLLM admits such a request but never schedules it.
/// Then check engine support via `ensure_pool_takes_modalities`. Set `router_processes`
/// whenever the gateway processes the items, including `--mm-processing router` and requests
/// that other modes send through the gateway's own pipeline.
pub(crate) fn ensure_model_accepts_media(
    registry: &WorkerRegistry,
    model_id: &str,
    plan: &MediaPlan,
    router_processes: bool,
    pixels_go_to: WorkerType,
) -> Result<(), Response> {
    if plan.is_empty() {
        return Ok(());
    }
    let pixel = pixel_modalities(plan);
    if !pixel.is_empty() && model_workers_language_model_only(registry, model_id, pixels_go_to) {
        let modalities = pixel
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        // Keep role names consistent with worker selection's vision refusal.
        let workers = match pixels_go_to {
            WorkerType::Prefill => "prefill workers",
            WorkerType::Encode => "encode workers",
            WorkerType::Regular | WorkerType::Decode => "workers",
        };
        return Err(error::bad_request(
            "multimodal_not_supported",
            format!(
                "{modalities} input is not supported by model '{model_id}': none of its {workers} \
                 accept vision input (the engine runs as a language model only, or its servicer \
                 does not carry media to it)"
            ),
        ));
    }
    ensure_pool_takes_modalities(registry, model_id, plan, router_processes)
}

/// Leave an empty pipeline pool to selection. HTTP workers belong to another router.
/// The matrix requires at least one supporting engine per modality. Selection checks the
/// chosen engine separately. If any pipeline worker accepts references, defer all modalities
/// (including audio) to the reference checks unless `router_processes` is set. Router
/// processing sends no references, so the matrix still applies.
fn ensure_pool_takes_modalities(
    registry: &WorkerRegistry,
    model_id: &str,
    plan: &MediaPlan,
    router_processes: bool,
) -> Result<(), Response> {
    media_facts(registry, model_id, |facts| {
        let engines = &facts.pipeline_engines;
        if engines.is_empty() || (!router_processes && facts.pipeline_takes_refs) {
            return Ok(());
        }
        for &modality in plan.modalities() {
            if engines
                .iter()
                .any(|&engine| runtime_supports_modality(engine, modality))
            {
                continue;
            }
            return Err(error::bad_request(
                "multimodal_not_supported",
                unsupported_modality_message(engines, modality),
            ));
        }
        Ok(())
    })
}

/// Preparation and selection must give the same code and message for the same unsupported
/// pair. Pass the pool's distinct engines in preparation or the selected engine alone.
fn unsupported_modality_message(runtimes: &[RuntimeType], modality: Modality) -> String {
    match runtimes {
        [runtime] => format!("backend {runtime} does not support {modality} inputs"),
        _ => format!(
            "backends {} do not support {modality} inputs",
            runtimes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Keep the matrix in sync with backend assembly. Precomputed image embeddings are a
/// TokenSpeed EPD feature. A `MediaPlan` can declare them even though `MediaBatch` cannot.
pub(crate) fn runtime_supports_modality(runtime: RuntimeType, modality: Modality) -> bool {
    match modality {
        Modality::Image => matches!(
            runtime,
            RuntimeType::Sglang | RuntimeType::Vllm | RuntimeType::Trtllm | RuntimeType::TokenSpeed
        ),
        Modality::ImageEmbeds => matches!(runtime, RuntimeType::TokenSpeed),
        Modality::Video => matches!(runtime, RuntimeType::Vllm | RuntimeType::TokenSpeed),
        Modality::Audio => matches!(runtime, RuntimeType::Vllm | RuntimeType::TokenSpeed),
    }
}

/// Check the format declared by `ModelProcessorSpec::encoder_input_format`.
pub(crate) fn runtime_reads_format(runtime: RuntimeType, format: EncoderInputFormat) -> bool {
    match format {
        EncoderInputFormat::Reference => true,
        EncoderInputFormat::Packed => matches!(runtime, RuntimeType::TokenSpeed),
    }
}

/// Every gRPC-pipeline worker registered for this model must read the format. An empty pool
/// passes so worker selection can report the missing workers.
pub(crate) fn fleet_reads_format(
    registry: &WorkerRegistry,
    model_id: &str,
    format: EncoderInputFormat,
) -> bool {
    media_facts(registry, model_id, |facts| {
        facts
            .pipeline_engines
            .iter()
            .all(|&engine| runtime_reads_format(engine, format))
    })
}

/// A mixed pool can pass preparation even if the selected engine rejects a modality.
/// A worker with a different engine may also register after preparation or after the
/// processor spec was applied, so check the encoder input format too.
pub(crate) fn ensure_backend_supports_modalities(
    runtime: RuntimeType,
    intermediate: &MultimodalIntermediate,
) -> Result<()> {
    anyhow::ensure!(
        runtime_reads_format(runtime, intermediate.encoder_input_format()),
        "this model's media was preprocessed into a format backend {runtime} does not read"
    );
    for batch in intermediate.batches() {
        let modality = batch.media.modality();
        if !runtime_supports_modality(runtime, modality) {
            anyhow::bail!(unsupported_modality_message(&[runtime], modality));
        }
    }
    Ok(())
}

/// `supports_vision` covers images and video. Engines may still take audio or precomputed
/// image embeddings with vision disabled. See [`runtime_supports_modality`].
fn is_pixel_modality(modality: Modality) -> bool {
    matches!(modality, Modality::Image | Modality::Video)
}

/// Selection requires a vision encoder for pixels in either the router's decoded batches
/// or the request's plan for worker-side processing.
pub(crate) fn request_needs_vision(
    intermediate: Option<&MultimodalIntermediate>,
    refs: Option<&MediaPlan>,
) -> bool {
    let decoded = intermediate
        .into_iter()
        .flat_map(MultimodalIntermediate::batches)
        .map(|batch| batch.media.modality());
    let referenced = refs.into_iter().flat_map(MediaPlan::modalities).copied();
    decoded.chain(referenced).any(is_pixel_modality)
}

/// Count decoded and referenced items by kind for Grand Central, excluding image embeddings.
/// The counts must hold pixels exactly when [`request_needs_vision`] is true.
pub(crate) fn media_counts(
    intermediate: Option<&MultimodalIntermediate>,
    refs: Option<&MediaPlan>,
) -> MediaCounts {
    let decoded = intermediate
        .into_iter()
        .flat_map(MultimodalIntermediate::batches)
        .map(|batch| (batch.media.modality(), batch.media.len()));
    let referenced = refs.into_iter().flat_map(|plan| {
        let counted = |kind: &Modality| (*kind, plan.count(*kind));
        plan.modalities().iter().map(counted)
    });
    let mut counts = MediaCounts::NONE;
    for (kind, items) in decoded.chain(referenced) {
        let count = match kind {
            Modality::Image => &mut counts.images,
            Modality::Audio => &mut counts.audio,
            Modality::Video => &mut counts.video,
            Modality::ImageEmbeds => continue,
        };
        *count = count.saturating_add(u16::try_from(items).unwrap_or(u16::MAX));
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_matrix_matches_backend_support() {
        use Modality::{Audio, Image, ImageEmbeds, Video};
        use RuntimeType::{Mlx, Sglang, TokenSpeed, Trtllm, Vllm};

        let cases = [
            (Sglang, Image, true),
            (Sglang, Video, false),
            (Sglang, Audio, false),
            (Vllm, Image, true),
            (Vllm, Video, true),
            (Vllm, Audio, true),
            (Trtllm, Image, true),
            (Trtllm, Video, false),
            (Trtllm, Audio, false),
            (TokenSpeed, Image, true),
            (TokenSpeed, Video, true),
            (TokenSpeed, Audio, true),
            (Mlx, Image, false),
            (Mlx, Video, false),
            (Mlx, Audio, false),
            (Sglang, ImageEmbeds, false),
            (Vllm, ImageEmbeds, false),
            (Trtllm, ImageEmbeds, false),
            (TokenSpeed, ImageEmbeds, true),
            (Mlx, ImageEmbeds, false),
        ];

        for (runtime, modality, expected) in cases {
            assert_eq!(
                runtime_supports_modality(runtime, modality),
                expected,
                "runtime={runtime} modality={modality} expected supported={expected}"
            );
        }
    }

    /// The multimodal gRPC path does not route to these runtimes.
    #[test]
    fn non_grpc_runtimes_support_no_modality() {
        for runtime in [RuntimeType::Unspecified, RuntimeType::External] {
            for modality in [Modality::Image, Modality::Video, Modality::Audio] {
                assert!(!runtime_supports_modality(runtime, modality));
            }
        }
    }

    #[test]
    fn pixel_modalities_are_image_and_video() {
        assert!(is_pixel_modality(Modality::Image));
        assert!(is_pixel_modality(Modality::Video));
        assert!(!is_pixel_modality(Modality::Audio));
        assert!(!is_pixel_modality(Modality::ImageEmbeds));
    }

    #[test]
    fn request_needs_vision_for_pixel_media_only() {
        use llm_multimodal::MediaContentPart;

        assert!(!request_needs_vision(None, None));

        let decoded = single_image_intermediate();
        assert!(request_needs_vision(Some(&decoded), None));

        let audio = MediaPlan::new([MediaContentPart::AudioUrl {
            url: "data:audio/wav;base64,AAAA".to_string().into(),
            uuid: None,
        }]);
        assert!(!audio.is_empty());
        assert!(!request_needs_vision(None, Some(&audio)));

        let image = MediaPlan::new([MediaContentPart::ImageUrl {
            url: "data:image/png;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }]);
        assert!(request_needs_vision(None, Some(&image)));
        assert!(!request_needs_vision(None, Some(&MediaPlan::default())));
    }

    #[test]
    fn a_requests_media_is_counted_by_kind() {
        use llm_multimodal::MediaContentPart;

        let image = || MediaContentPart::ImageUrl {
            url: "data:image/png;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        };
        let audio = || MediaContentPart::AudioUrl {
            url: "data:audio/wav;base64,AAAA".to_string().into(),
            uuid: None,
        };
        let video = MediaContentPart::VideoUrl {
            url: "data:video/mp4;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            fps: None,
            max_long_side_pixel: None,
        };
        let counted = |decoded: Option<&MultimodalIntermediate>, refs: Option<&MediaPlan>| {
            let counts = media_counts(decoded, refs);
            assert_eq!(
                counts.holds_pixels(),
                request_needs_vision(decoded, refs),
                "{counts:?}"
            );
            (counts.images, counts.audio, counts.video)
        };

        assert_eq!(media_counts(None, None), MediaCounts::NONE);
        let decoded = single_image_intermediate();
        assert_eq!(counted(Some(&decoded), None), (1, 0, 0));
        let mixed = MediaPlan::new([image(), audio(), image(), video, audio(), audio()]);
        assert_eq!(counted(None, Some(&mixed)), (2, 3, 1));
        assert_eq!(counted(None, Some(&MediaPlan::new([audio()]))), (0, 1, 0));
        let embeds = MediaPlan::new([MediaContentPart::ImageEmbeds {
            payload: serde_json::Value::Null,
            uuid: None,
        }]);
        assert_eq!(counted(None, Some(&embeds)), (0, 0, 0));
    }

    fn single_image_intermediate() -> MultimodalIntermediate {
        use std::{collections::HashMap, sync::Arc};

        use llm_multimodal::{
            EncoderFieldLayouts, ImageDetail, ImageFrame, ImageSource, PlaceholderRange,
            PreprocessedEncoderInputs,
        };
        use ndarray::{ArrayD, IxDyn};

        use super::super::{MediaBatch, PrecomputedMultimodalIntermediate, PromptBinding};

        MultimodalIntermediate::try_new(vec![PrecomputedMultimodalIntermediate {
            preprocessed: PreprocessedEncoderInputs {
                encoder_input: ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![1.0])
                    .unwrap()
                    .into(),
                feature_token_counts: vec![1],
                item_sizes: vec![(1, 1)],
                model_specific: HashMap::new(),
            },
            media: MediaBatch::Images(vec![Arc::new(ImageFrame::new(
                image::DynamicImage::new_rgb8(1, 1),
                bytes::Bytes::from_static(b"image"),
                ImageDetail::Auto,
                ImageSource::InlineBytes,
                "image-hash".to_string(),
            ))]),
            bindings: vec![PromptBinding {
                item_index: 0,
                prompt_ordinal: 0,
                structural: PlaceholderRange {
                    offset: 0,
                    length: 1,
                },
                patches: vec![],
            }],
            placeholder_token_id: Some(10),
            field_layouts: EncoderFieldLayouts::default(),
            keep_on_cpu_keys: vec![],
            encoder_input_key: None,
        }])
        .unwrap()
    }

    #[test]
    fn early_check_gates_backend_modality() {
        let intermediate = single_image_intermediate();

        assert!(ensure_backend_supports_modalities(RuntimeType::Sglang, &intermediate).is_ok());

        let err = ensure_backend_supports_modalities(RuntimeType::Mlx, &intermediate).unwrap_err();
        assert_eq!(err.to_string(), "backend mlx does not support image inputs");
    }

    #[test]
    fn packed_inputs_reach_only_an_engine_that_reads_them() {
        let intermediate =
            single_image_intermediate().with_encoder_input_format(EncoderInputFormat::Packed);
        assert!(ensure_backend_supports_modalities(RuntimeType::TokenSpeed, &intermediate).is_ok());
        let err = ensure_backend_supports_modalities(RuntimeType::Vllm, &intermediate).unwrap_err();
        assert!(err.to_string().contains("does not read"), "{err}");
    }

    mod pool {
        use std::sync::Arc;

        use llm_multimodal::MediaContentPart;
        use openai_protocol::model_card::ModelCard;
        use smg_worker::identity::basic::{ConnectionMode, WorkerType};

        use super::*;
        use crate::routers::{
            common::snapshot::test_support::{grpc_worker, registry_with},
            grpc::backend_client::BasicWorkerBuilder,
        };

        const MODEL: &str = "pool-test-model";
        const REGULAR: WorkerType = WorkerType::Regular;

        fn worker_of(url: &str, runtime: RuntimeType, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
            grpc_worker(url, MODEL, runtime, labels)
        }

        fn worker(url: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
            worker_of(url, RuntimeType::Vllm, labels)
        }

        fn role_worker(url: &str, worker_type: WorkerType, vision: bool) -> Arc<dyn Worker> {
            let vision = if vision { "true" } else { "false" };
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(worker_type)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .label(SUPPORTS_VISION_LABEL, vision)
                    .build(),
            )
        }

        fn engine_worker(url: &str, runtime: RuntimeType) -> Arc<dyn Worker> {
            worker_of(url, runtime, &[])
        }

        fn image_part() -> MediaContentPart {
            MediaContentPart::ImageUrl {
                url: "data:image/png;base64,AAAA".to_string().into(),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            }
        }

        fn audio_part() -> MediaContentPart {
            MediaContentPart::AudioUrl {
                url: "data:audio/wav;base64,AAAA".to_string().into(),
                uuid: None,
            }
        }

        fn image_plan() -> MediaPlan {
            MediaPlan::new([image_part()])
        }

        fn video_part() -> MediaContentPart {
            MediaContentPart::VideoUrl {
                url: "data:video/mp4;base64,AAAA".to_string().into(),
                detail: None,
                uuid: None,
                fps: Some(0.5),
                max_long_side_pixel: None,
            }
        }

        fn video_plan() -> MediaPlan {
            MediaPlan::new([video_part()])
        }

        async fn refusal(response: Response) -> (String, String) {
            assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
            let code = response.headers()[error::HEADER_X_SMG_ERROR_CODE]
                .to_str()
                .expect("code header")
                .to_string();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("drain body");
            let body: serde_json::Value = serde_json::from_slice(&body).expect("json error body");
            assert_eq!(body["error"]["code"], code, "{body}");
            let message = body["error"]["message"]
                .as_str()
                .expect("message")
                .to_string();
            (code, message)
        }

        #[tokio::test]
        async fn video_to_a_pool_whose_engines_take_no_video_is_refused_before_the_decode() {
            let pool = registry_with(vec![engine_worker(
                "grpc://10.0.0.1:1",
                RuntimeType::Sglang,
            )]);
            let response = ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR)
                .unwrap_err();
            let (code, message) = refusal(response).await;
            assert_eq!(code, "multimodal_not_supported");
            assert_eq!(message, "backend sglang does not support video inputs");

            assert!(
                ensure_model_accepts_media(&pool, MODEL, &image_plan(), false, REGULAR).is_ok()
            );
            for runtime in [RuntimeType::Vllm, RuntimeType::TokenSpeed] {
                let pool = registry_with(vec![engine_worker("grpc://10.0.0.1:1", runtime)]);
                assert!(
                    ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR).is_ok(),
                    "{runtime}"
                );
            }
        }

        /// Only native SGLang reference workers may fetch and preprocess video at the destination.
        #[test]
        fn sglang_video_requires_an_advertised_native_media_processor() {
            use crate::routers::grpc::multimodal::refs::MM_PROCESSOR_LABEL;

            for (processor, expected) in [("", false), ("python", false), ("smg", true)] {
                let pool = registry_with(vec![worker_of(
                    "grpc://10.0.0.1:1",
                    RuntimeType::Sglang,
                    &[(MM_PROCESSOR_LABEL, processor)],
                )]);
                assert_eq!(
                    ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR).is_ok(),
                    expected,
                    "processor={processor:?}"
                );
            }
        }

        #[tokio::test]
        async fn the_preparation_refusal_reads_as_the_selection_refusal() {
            let mlx = registry_with(vec![engine_worker("grpc://10.0.0.1:1", RuntimeType::Mlx)]);
            let early =
                ensure_model_accepts_media(&mlx, MODEL, &image_plan(), false, REGULAR).unwrap_err();
            let (_, early_message) = refusal(early).await;
            let late =
                ensure_backend_supports_modalities(RuntimeType::Mlx, &single_image_intermediate())
                    .unwrap_err();
            assert_eq!(early_message, late.to_string());

            let two = registry_with(vec![
                engine_worker("grpc://10.0.0.1:1", RuntimeType::Trtllm),
                engine_worker("grpc://10.0.0.2:1", RuntimeType::Sglang),
            ]);
            let response =
                ensure_model_accepts_media(&two, MODEL, &video_plan(), false, REGULAR).unwrap_err();
            let (_, message) = refusal(response).await;
            assert_eq!(
                message,
                "backends sglang, trtllm do not support video inputs"
            );
        }

        #[tokio::test]
        async fn audio_follows_the_matrix_unless_a_worker_processes_media_itself() {
            use crate::routers::grpc::multimodal::refs::MM_PROCESSOR_LABEL;

            let audio = MediaPlan::new([audio_part()]);
            let vllm = registry_with(vec![engine_worker("grpc://10.0.0.1:1", RuntimeType::Vllm)]);
            assert!(ensure_model_accepts_media(&vllm, MODEL, &audio, false, REGULAR).is_ok());
            let sglang = registry_with(vec![engine_worker(
                "grpc://10.0.0.1:1",
                RuntimeType::Sglang,
            )]);
            let response =
                ensure_model_accepts_media(&sglang, MODEL, &audio, false, REGULAR).unwrap_err();
            let (code, message) = refusal(response).await;
            assert_eq!(code, "multimodal_not_supported");
            assert_eq!(message, "backend sglang does not support audio inputs");

            let tokenspeed = registry_with(vec![engine_worker(
                "grpc://10.0.0.1:1",
                RuntimeType::TokenSpeed,
            )]);
            assert!(ensure_model_accepts_media(&tokenspeed, MODEL, &audio, false, REGULAR).is_ok());

            let refs = registry_with(vec![worker(
                "grpc://10.0.0.1:1",
                &[(MM_PROCESSOR_LABEL, "inprocess")],
            )]);
            assert!(worker_accepts_media_refs(
                refs.get_by_model(MODEL)[0].as_ref()
            ));
            assert!(ensure_model_accepts_media(&refs, MODEL, &audio, false, REGULAR).is_ok());
        }

        #[test]
        fn a_workers_own_processor_takes_nothing_off_the_matrix_where_the_router_processes() {
            use crate::routers::grpc::multimodal::refs::MM_PROCESSOR_LABEL;

            let audio = MediaPlan::new([audio_part()]);
            let refs = registry_with(vec![worker(
                "grpc://10.0.0.1:1",
                &[(MM_PROCESSOR_LABEL, "inprocess")],
            )]);
            assert!(ensure_model_accepts_media(&refs, MODEL, &audio, true, REGULAR).is_ok());
            assert!(ensure_model_accepts_media(&refs, MODEL, &image_plan(), true, REGULAR).is_ok());
        }

        #[test]
        fn a_mixed_or_empty_pool_is_left_to_selection() {
            let mixed = registry_with(vec![
                engine_worker("grpc://10.0.0.1:1", RuntimeType::Sglang),
                engine_worker("grpc://10.0.0.2:1", RuntimeType::Vllm),
            ]);
            assert!(
                ensure_model_accepts_media(&mixed, MODEL, &video_plan(), false, REGULAR).is_ok()
            );
            assert!(ensure_model_accepts_media(
                &registry_with(vec![]),
                MODEL,
                &video_plan(),
                false,
                REGULAR
            )
            .is_ok());
            let http: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://10.0.0.3:1")
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Regular)
                    .runtime_type(RuntimeType::Sglang)
                    .connection_mode(ConnectionMode::Http)
                    .build(),
            );
            assert!(ensure_model_accepts_media(
                &registry_with(vec![http]),
                MODEL,
                &video_plan(),
                false,
                REGULAR
            )
            .is_ok());
        }

        #[tokio::test]
        async fn the_language_model_only_rule_answers_before_the_matrix() {
            let pool = registry_with(vec![worker_of(
                "grpc://10.0.0.1:1",
                RuntimeType::Sglang,
                &[(SUPPORTS_VISION_LABEL, "false")],
            )]);
            let response = ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR)
                .unwrap_err();
            let (code, message) = refusal(response).await;
            assert_eq!(code, "multimodal_not_supported");
            assert!(
                message.starts_with(&format!("video input is not supported by model '{MODEL}'")),
                "{message}"
            );
        }

        #[test]
        fn pool_is_language_model_only_when_every_worker_says_so() {
            let lmo = |url| worker(url, &[(SUPPORTS_VISION_LABEL, "false")]);
            let vision = |url| worker(url, &[(SUPPORTS_VISION_LABEL, "true")]);
            let unlabeled = |url| worker(url, &[]);

            let all_lmo = registry_with(vec![lmo("grpc://10.0.0.1:1"), lmo("grpc://10.0.0.2:1")]);
            assert!(model_workers_language_model_only(&all_lmo, MODEL, REGULAR));

            let mixed = registry_with(vec![lmo("grpc://10.0.0.1:1"), vision("grpc://10.0.0.2:1")]);
            assert!(!model_workers_language_model_only(&mixed, MODEL, REGULAR));

            let legacy = registry_with(vec![
                lmo("grpc://10.0.0.1:1"),
                unlabeled("grpc://10.0.0.2:1"),
            ]);
            assert!(!model_workers_language_model_only(&legacy, MODEL, REGULAR));

            let empty = registry_with(vec![]);
            assert!(!model_workers_language_model_only(&empty, MODEL, REGULAR));
            assert!(!model_workers_language_model_only(
                &all_lmo,
                "another-model",
                REGULAR
            ));
        }

        #[test]
        fn a_fleet_reads_packed_inputs_unless_another_engine_is_registered() {
            let packed = |registry: &WorkerRegistry| {
                fleet_reads_format(registry, MODEL, EncoderInputFormat::Packed)
            };
            let tokenspeed = |url| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(MODEL))
                        .worker_type(WorkerType::Regular)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .connection_mode(ConnectionMode::Grpc)
                        .build(),
                )
            };
            assert!(packed(&registry_with(vec![])));
            assert!(packed(&registry_with(vec![tokenspeed(
                "grpc://10.0.0.1:1"
            )])));
            let mixed = registry_with(vec![
                tokenspeed("grpc://10.0.0.1:1"),
                worker("grpc://10.0.0.2:1", &[]),
            ]);
            assert!(!packed(&mixed));
            assert!(fleet_reads_format(
                &mixed,
                MODEL,
                EncoderInputFormat::Reference
            ));
            let http: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://10.0.0.3:1")
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Regular)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Http)
                    .build(),
            );
            assert!(packed(&registry_with(vec![
                tokenspeed("grpc://10.0.0.1:1"),
                http
            ])));
        }

        #[test]
        fn a_worker_registered_after_the_first_read_moves_the_kept_answers() {
            let packed = |registry: &WorkerRegistry| {
                fleet_reads_format(registry, MODEL, EncoderInputFormat::Packed)
            };
            let registry = registry_with(vec![worker_of(
                "grpc://10.0.0.1:1",
                RuntimeType::TokenSpeed,
                &[(SUPPORTS_VISION_LABEL, "false")],
            )]);
            assert!(model_workers_language_model_only(&registry, MODEL, REGULAR));
            assert!(packed(&registry));

            assert!(registry
                .register(worker("grpc://10.0.0.2:1", &[]))
                .is_some());
            assert!(!model_workers_language_model_only(
                &registry, MODEL, REGULAR
            ));
            assert!(!packed(&registry));
        }

        #[tokio::test]
        async fn a_pair_is_judged_by_its_prefill_workers() {
            const PAIR: WorkerType = WorkerType::Prefill;
            let prefill = |url, vision| role_worker(url, WorkerType::Prefill, vision);
            let decode = |url, vision| role_worker(url, WorkerType::Decode, vision);

            let decode_alone = registry_with(vec![decode("grpc://10.0.0.1:1", false)]);
            assert!(!model_workers_language_model_only(
                &decode_alone,
                MODEL,
                PAIR
            ));
            for plan in [image_plan(), video_plan(), MediaPlan::new([audio_part()])] {
                assert!(
                    ensure_model_accepts_media(&decode_alone, MODEL, &plan, false, PAIR).is_ok()
                );
            }

            let no_encoder_on_the_prefill_side = registry_with(vec![
                prefill("grpc://10.0.0.1:1", false),
                decode("grpc://10.0.0.2:1", true),
            ]);
            let response = ensure_model_accepts_media(
                &no_encoder_on_the_prefill_side,
                MODEL,
                &image_plan(),
                false,
                PAIR,
            )
            .unwrap_err();
            let (code, message) = refusal(response).await;
            assert_eq!(code, "multimodal_not_supported");
            assert!(
                message.starts_with(&format!(
                    "image input is not supported by model '{MODEL}': none of its prefill workers"
                )),
                "{message}"
            );

            let as_deployed = registry_with(vec![
                prefill("grpc://10.0.0.1:1", true),
                decode("grpc://10.0.0.2:1", false),
            ]);
            assert!(
                ensure_model_accepts_media(&as_deployed, MODEL, &image_plan(), false, PAIR).is_ok()
            );
        }

        #[test]
        fn an_encode_fleet_is_judged_by_its_encode_workers() {
            const FLEET: WorkerType = WorkerType::Encode;
            let rest = || {
                vec![
                    role_worker("grpc://10.0.0.2:1", WorkerType::Prefill, false),
                    role_worker("grpc://10.0.0.3:1", WorkerType::Decode, false),
                ]
            };
            let with_encode = |vision| {
                let mut workers = rest();
                workers.push(role_worker("grpc://10.0.0.1:1", WorkerType::Encode, vision));
                registry_with(workers)
            };

            let as_deployed = with_encode(true);
            assert!(
                ensure_model_accepts_media(&as_deployed, MODEL, &image_plan(), false, FLEET)
                    .is_ok()
            );

            let encode_gone = registry_with(rest());
            assert!(!model_workers_language_model_only(
                &encode_gone,
                MODEL,
                FLEET
            ));
            assert!(
                ensure_model_accepts_media(&encode_gone, MODEL, &image_plan(), false, FLEET)
                    .is_ok()
            );
            // In pair mode, prefill would receive the pixels and has no encoder here.
            assert!(model_workers_language_model_only(
                &encode_gone,
                MODEL,
                WorkerType::Prefill
            ));

            let no_encoder = with_encode(false);
            assert!(
                ensure_model_accepts_media(&no_encoder, MODEL, &image_plan(), false, FLEET)
                    .is_err()
            );
        }

        #[test]
        fn the_regular_workers_are_judged_without_the_other_roles() {
            let regular = |url, vision| role_worker(url, WorkerType::Regular, vision);
            let without = registry_with(vec![
                regular("grpc://10.0.0.1:1", false),
                role_worker("grpc://10.0.0.2:1", WorkerType::Encode, true),
            ]);
            assert!(model_workers_language_model_only(&without, MODEL, REGULAR));
            let with = registry_with(vec![
                regular("grpc://10.0.0.1:1", true),
                role_worker("grpc://10.0.0.2:1", WorkerType::Decode, false),
            ]);
            assert!(!model_workers_language_model_only(&with, MODEL, REGULAR));
        }

        #[test]
        fn media_to_a_language_model_only_pool_is_a_bad_request() {
            let all_lmo = registry_with(vec![worker(
                "grpc://10.0.0.1:1",
                &[(SUPPORTS_VISION_LABEL, "false")],
            )]);
            let response = ensure_model_accepts_media(
                &all_lmo,
                MODEL,
                &image_plan(),
                false,
                WorkerType::Regular,
            )
            .unwrap_err();
            assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
            assert_eq!(
                response.headers()[error::HEADER_X_SMG_ERROR_CODE],
                "multimodal_not_supported"
            );

            assert!(ensure_model_accepts_media(
                &all_lmo,
                MODEL,
                &MediaPlan::default(),
                false,
                REGULAR
            )
            .is_ok());

            let vision = registry_with(vec![worker(
                "grpc://10.0.0.1:1",
                &[(SUPPORTS_VISION_LABEL, "true")],
            )]);
            assert!(
                ensure_model_accepts_media(&vision, MODEL, &image_plan(), false, REGULAR).is_ok()
            );
        }

        #[tokio::test]
        async fn audio_to_a_language_model_only_pool_is_not_refused_by_the_label() {
            let audio = MediaPlan::new([audio_part()]);
            assert!(!audio.is_empty());
            assert!(pixel_modalities(&audio).is_empty());
            let takes_audio = registry_with(vec![worker_of(
                "grpc://10.0.0.1:1",
                RuntimeType::TokenSpeed,
                &[(SUPPORTS_VISION_LABEL, "false")],
            )]);
            assert!(
                ensure_model_accepts_media(&takes_audio, MODEL, &audio, false, REGULAR).is_ok()
            );

            let all_lmo = registry_with(vec![worker(
                "grpc://10.0.0.1:1",
                &[(SUPPORTS_VISION_LABEL, "false")],
            )]);
            assert!(ensure_model_accepts_media(&all_lmo, MODEL, &audio, false, REGULAR).is_ok());

            let mixed = MediaPlan::new([audio_part(), image_part()]);
            assert_eq!(pixel_modalities(&mixed), vec![Modality::Image]);
            let response =
                ensure_model_accepts_media(&all_lmo, MODEL, &mixed, false, REGULAR).unwrap_err();
            let (code, message) = refusal(response).await;
            assert_eq!(code, "multimodal_not_supported");
            assert!(
                message.starts_with("image input is not supported by model"),
                "{message}"
            );
        }

        #[test]
        fn ensure_model_accepts_media_ignores_alias_to_language_model_only_worker() {
            let backup: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://10.0.0.9:1")
                    .model(ModelCard::new("backup-text-only").with_alias(MODEL))
                    .worker_type(WorkerType::Regular)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .label(SUPPORTS_VISION_LABEL, "false")
                    .build(),
            );
            let registry = registry_with(vec![backup]);
            assert!(
                ensure_model_accepts_media(&registry, MODEL, &image_plan(), false, REGULAR).is_ok(),
                "canonical capability lookup must ignore an alias pointing to a text-only worker"
            );
        }
    }
}
