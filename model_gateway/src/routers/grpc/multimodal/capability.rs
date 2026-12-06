//! Backend x modality capability: the single source of truth for which gRPC
//! engine supports which input modality.
//!
//! Previously this was implicit and duplicated across assembly (per-backend
//! `into_single_image_batch` / `into_single_vision_batch` / ad-hoc `bail!`s with
//! divergent messages). Centralizing it here lets the pipeline refuse an
//! unsupported (engine, modality) request in preparation -- on the request's
//! declared parts, against the engines of the model's registered workers,
//! before any media is fetched or decoded -- and again at worker selection
//! for the pools preparation lets through, once the runtime is known and
//! before request building assembles the payload, with one consistent
//! message; and lets assembly assert against the same matrix as defense in
//! depth.

use std::{collections::HashMap, sync::Arc};

use anyhow::Result;
use axum::response::Response;
use llm_multimodal::{EncoderInputFormat, Modality};
use smg_grand_central::engine::MediaCounts;
use smg_worker::{
    identity::basic::{RuntimeType, Worker, WorkerType, MOONCAKE_CONNECTOR, NIXL_CONNECTOR},
    labels::SUPPORTS_VISION_LABEL,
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

/// What the media gates read from a model's workers together, before one of
/// them is selected. The answers depend on the membership alone: a worker
/// holds its labels, its connection mode and its engine from its
/// construction, and a request changes none of them. So a membership
/// snapshot keeps them ([`ModelWorkerSnapshot::media`]), and a media request
/// walks no worker for them, however many workers the model has.
///
/// [`ModelWorkerSnapshot::media`]: crate::routers::common::snapshot::ModelWorkerSnapshot::media
#[derive(Debug)]
pub(crate) struct MediaFacts {
    /// The smallest encoder budget a worker advertises.
    pub(super) encoder_budget: Option<usize>,
    /// Per modality, the smallest item limit a worker advertises.
    pub(super) item_limits: HashMap<Modality, EngineItemLimit>,
    /// Per role a request's pixels go to, whether its workers all run
    /// without a vision encoder.
    language_model_only: WithoutEncoder,
    /// The engines of the gRPC-pipeline workers, sorted, each once.
    pipeline_engines: Vec<RuntimeType>,
    /// A gRPC-pipeline worker processes media references itself.
    pipeline_takes_refs: bool,
}

/// Whether a role has a registered worker and every worker of it runs
/// without a vision encoder, for the three roles a request's pixels go to
/// in one of the router's modes: the regular workers, a prefill/decode
/// pair's prefill workers, and the encode workers of an encode/prefill/
/// decode fleet. A decode worker is not judged here: worker selection asks
/// its side for the encoder, for the request shapes that need one there
/// (a request of more than one sample, whose decode side runs the encoder
/// itself).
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

    /// The answer for the workers of `role`. The decode role answers
    /// nothing: no mode sends a request's pixels to it first.
    fn of(self, role: WorkerType) -> bool {
        match role {
            WorkerType::Regular => self.regular,
            WorkerType::Prefill => self.prefill,
            WorkerType::Encode => self.encode,
            WorkerType::Decode => false,
        }
    }
}

/// The answers a snapshot keeps, read from its members.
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

/// `read` over what the generation of `model_id` keeps for the media gates
/// ([`MediaFacts`]). A model no worker serves reads the answers of an empty
/// membership.
pub(super) fn media_facts<T>(
    registry: &WorkerRegistry,
    model_id: &str,
    read: impl FnOnce(&MediaFacts) -> T,
) -> T {
    match registry.model_generation(model_id) {
        Some(snapshot) => read(snapshot.media(read_media_facts)),
        None => read(&read_media_facts(&[])),
    }
}

/// Whether the worker's engine runs without a vision encoder (a vLLM
/// `--language-model-only` worker), so no pixel payload may reach it. Absent
/// label (non-vLLM runtimes, older servicers) reads as vision-capable so
/// behavior stays as today.
pub(crate) fn worker_language_model_only(worker: &dyn Worker) -> bool {
    worker
        .metadata()
        .spec
        .labels
        .get(SUPPORTS_VISION_LABEL)
        .is_some_and(|value| value == "false")
}

/// Whether `worker` can take a media-references request's decode side
/// stripped to text and content hashes, without processing the references
/// itself: a vLLM engine running as a language model only, on the NIXL
/// connector, whose relayed handoff always asks the prefill side for its
/// media identity. The vLLM sequential dispatch alone builds that side
/// (`sequential_pd`). A pair of another runtime sends its decode side the
/// references themselves. A Mooncake pair asks for the identity only when
/// its prefill has an engine id, which a decode worker cannot answer for, so
/// its workers stay held to the references predicate too.
pub(crate) fn worker_takes_stripped_refs_side(worker: &dyn Worker) -> bool {
    decode_takes_media_identity(worker)
        && worker.metadata().spec.kv_connector.as_deref() == Some(NIXL_CONNECTOR)
}

/// Whether a decode worker's side of a single-sample media-references
/// request is made of its prefill's media identity: a vLLM engine running as
/// a language model only, which the sequential dispatch serves
/// `RefsThenIdentity` whether or not it processes references itself
/// (`sequential_pd`). Paired with a prefill that returns no identity
/// ([`prefill_returns_media_identity`]), the dispatch refuses the request.
pub(crate) fn decode_takes_media_identity(worker: &dyn Worker) -> bool {
    worker.metadata().spec.runtime_type == RuntimeType::Vllm && worker_language_model_only(worker)
}

/// Whether `worker`, a prefill worker, returns the media identity a
/// stripped references side is made of ([`decode_takes_media_identity`]):
/// the sequential dispatch asks it for one on its connector
/// (`sequential_pd::solicits_identity`): NIXL always, Mooncake when its
/// handoff is minted an engine id (`kv_transfer::mints_kv_engine_id`, the
/// dispatch's reading without its warning), and no other connector. The
/// dispatch reads a pair's connector off its prefill, so a decode paired
/// with a prefill on no connector, which lenient pairing allows, is asked
/// for no identity and refuses the request.
pub(crate) fn prefill_returns_media_identity(worker: &dyn Worker) -> bool {
    let spec = &worker.metadata().spec;
    spec.runtime_type == RuntimeType::Vllm
        && match spec.kv_connector.as_deref() {
            Some(NIXL_CONNECTOR) => true,
            Some(MOONCAKE_CONNECTOR) => mints_kv_engine_id(worker),
            _ => false,
        }
}

/// Whether every worker of `model_id` that a request's pixels go to runs
/// without a vision encoder (`supports_vision=false`, see
/// [`SUPPORTS_VISION_LABEL`]). `pixels_go_to` is the role that takes them in
/// the router's mode: the regular workers, a prefill/decode pair's prefill
/// workers, the encode workers of an encode/prefill/decode fleet. Such a
/// pool takes no pixel payload at all: a vLLM engine admits the request and
/// never schedules it (encoder-cache budget 0), so a request carrying images
/// or video must be refused before any of it is decoded, preprocessed or
/// dispatched. The other roles are not counted: a pair's decode workers run
/// without the encoder while its prefill workers have it, and their label
/// does not say whether the model accepts images. A role with no registered
/// worker reads as capable: worker selection answers for it (for a pair
/// whose prefill workers are down, the `no_available_workers` 503 a text
/// request gets then). So does a mixed pool (some workers with the vision
/// encoder, some without, or unlabeled: a rolling redeploy, or the vision
/// workers unhealthy): its image requests go on to worker selection, which
/// keeps them off the workers without the encoder ([`request_needs_vision`]
/// is the demand) and refuses them the same way once no candidate has one.
fn model_workers_language_model_only(
    registry: &WorkerRegistry,
    model_id: &str,
    pixels_go_to: WorkerType,
) -> bool {
    media_facts(registry, model_id, |facts| {
        facts.language_model_only.of(pixels_go_to)
    })
}

/// The modalities of `plan` that need a vision encoder: the pixel payloads
/// the `supports_vision` label speaks for. Audio and pre-computed image
/// embeddings are not among them: an engine may take those with every visual
/// input disabled, and whether a runtime takes them at all is the capability
/// matrix's call ([`runtime_supports_modality`]).
fn pixel_modalities(plan: &MediaPlan) -> Vec<Modality> {
    plan.modalities()
        .iter()
        .copied()
        .filter(|modality| is_pixel_modality(*modality))
        .collect()
}

/// Refuse a request's media that no worker of `model_id` takes. Runs in
/// preparation, on the request's declared parts, before any byte of media
/// is fetched, decoded or preprocessed; the answers never depended on the
/// decode. Two rules:
///
/// - images and video to a pool whose every worker of the role the pixels
///   go to (`pixels_go_to`) is language model only (the `supports_vision`
///   label): the same prompt 400 the public API gives image input to a model
///   without vision, instead of a dispatch the engine never schedules;
/// - a modality no registered pipeline worker's engine takes (the capability
///   matrix, [`runtime_supports_modality`]): the refusal worker selection
///   gives for the pair after the decode ([`ensure_backend_supports_modalities`]),
///   with the same code and sentence.
///
/// A plan without media passes. So does a model with no registered pipeline
/// workers (selection answers for it), and a pool of mixed engines where at
/// least one takes the modality: selection then answers for the worker it
/// picks. A worker that processes media references itself
/// ([`worker_accepts_media_refs`]) counts as taking every modality here:
/// what its engine's own processor takes, audio among them, is the
/// reference gates' call, not the matrix's. Not where the gateway processes
/// the items itself (`router_processes`): under `--mm-processing router`,
/// and for a request another mode placed on the gateway's own pipeline. No
/// reference travels to a worker there, and the matrix alone answers.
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
        // The workers judged, as worker selection names them in its own
        // refusal of the same request.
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

/// The matrix rule of [`ensure_model_accepts_media`]: every modality of
/// `plan` has a registered pipeline worker of `model_id` that takes it;
/// otherwise the refusal names the pool's engines and the modality. A worker
/// takes a modality when its engine does by the matrix, or when it processes
/// media references itself and the reference gates decide, unless the
/// gateway processes the media and hands the worker no reference
/// (`router_processes`: the router mode, or a request another mode placed
/// on the gateway's own pipeline). HTTP workers of the model sit in another
/// router's pool and never receive the gateway's media.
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

/// The sentence an (engine, modality) refusal carries, the same in
/// preparation ([`ensure_model_accepts_media`]) and at worker selection
/// ([`ensure_backend_supports_modalities`]), so a client sees one refusal
/// whichever check answers. `runtimes` are the distinct engines that would
/// have taken the request: the selected worker's, or every one of the pool's.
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

/// Whether `runtime` accepts multimodal inputs of `modality`.
///
/// This is the authoritative capability matrix. Truth, transcribed from the
/// per-backend assembly arms:
/// - Image: SGLang, vLLM, TRT-LLM, TokenSpeed
/// - ImageEmbeds: TokenSpeed only (pre-computed embeddings are an EPD feature)
/// - Video: vLLM, TokenSpeed
/// - Audio: vLLM, TokenSpeed
/// - MLX: none
///
/// `Modality::ImageEmbeds` cannot actually reach either check today because a
/// plan's parts and a [`crate::routers::grpc::multimodal::MediaBatch`] only
/// ever carry Image/Video/Audio; it is kept in the matrix for
/// correctness/defense in depth.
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

/// Whether `runtime`'s models read encoder inputs in `format` (see
/// `ModelProcessorSpec::encoder_input_format`).
pub(crate) fn runtime_reads_format(runtime: RuntimeType, format: EncoderInputFormat) -> bool {
    match format {
        EncoderInputFormat::Reference => true,
        EncoderInputFormat::Packed => matches!(runtime, RuntimeType::TokenSpeed),
    }
}

/// Whether every gRPC-pipeline worker registered for `model_id` reads
/// `format`. HTTP workers of the model sit in another router's pool and never
/// receive the gateway's tensors. With none registered yet the format is
/// readable, so the request fails at worker selection as for any model.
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

/// Reject an unsupported (backend, modality) pair at worker selection, once
/// the runtime is known and before request building assembles the payload.
/// Preparation refused the request already when no worker of the model took
/// a modality ([`ensure_model_accepts_media`]); this answers, with the same
/// sentence, for the pools it let through: the pick landed on a worker whose
/// engine does not take the modality (a pool of mixed engines, a worker
/// registered after preparation), or the media was preprocessed into an
/// encoder input format the selected engine does not read.
pub(crate) fn ensure_backend_supports_modalities(
    runtime: RuntimeType,
    intermediate: &MultimodalIntermediate,
) -> Result<()> {
    // A worker of another engine may have registered since the spec was applied.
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

/// Whether `modality` is a pixel payload that needs a vision encoder: image
/// or video, the inputs the `supports_vision` label speaks for. Audio and
/// pre-computed image embeddings are not: an engine may take those with its
/// visual inputs disabled, and whether a runtime takes them at all is
/// [`runtime_supports_modality`]'s call.
fn is_pixel_modality(modality: Modality) -> bool {
    matches!(modality, Modality::Image | Modality::Video)
}

/// Whether a request needs a worker with a vision encoder: a pixel modality
/// among its decoded batches (`intermediate`, router-side processing) or in
/// its media-reference plan (`refs`, worker-side processing). A worker
/// without one ([`worker_language_model_only`]) admits such a request and
/// never schedules it, so worker selection keeps the request off it.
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

/// The media a request carries, by count, as Grand Central reads a
/// request's: the items of its decoded batches and of its media-reference
/// plan, each under its kind. An image handed as embeddings is no pixel
/// ([`is_pixel_modality`]) and is counted under none. So the counts hold an
/// image or a video exactly where the request needs a vision encoder
/// ([`request_needs_vision`]).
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

    /// The full backend x modality matrix, mirroring the pre-refactor assembly
    /// dispatch so a behavior change surfaces here.
    #[test]
    fn capability_matrix_matches_backend_support() {
        use Modality::{Audio, Image, ImageEmbeds, Video};
        use RuntimeType::{Mlx, Sglang, TokenSpeed, Trtllm, Vllm};

        // (runtime, modality, expected_supported)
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
            // ImageEmbeds is a TokenSpeed-only EPD feature.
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

    /// Non-gRPC runtimes are never routed to the multimodal gRPC path; they
    /// support nothing here.
    #[test]
    fn non_grpc_runtimes_support_no_modality() {
        for runtime in [RuntimeType::Unspecified, RuntimeType::External] {
            for modality in [Modality::Image, Modality::Video, Modality::Audio] {
                assert!(!runtime_supports_modality(runtime, modality));
            }
        }
    }

    /// Only image and video need a vision encoder; audio and pre-computed
    /// embeddings go by the runtime matrix alone.
    #[test]
    fn pixel_modalities_are_image_and_video() {
        assert!(is_pixel_modality(Modality::Image));
        assert!(is_pixel_modality(Modality::Video));
        assert!(!is_pixel_modality(Modality::Audio));
        assert!(!is_pixel_modality(Modality::ImageEmbeds));
    }

    /// A request needs vision for an image among its decoded batches or in
    /// its reference plan, and not for audio alone or for no media at all.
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

    /// A request's media is counted by kind, over its decoded batches and
    /// its reference plan, and an image handed as embeddings under none. So
    /// the counts hold pixels exactly where the request needs vision.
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
        // An image stated as embeddings is no pixel.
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

    /// The early check accepts a supported (backend, modality) pair and rejects
    /// an unsupported one with the single consistent message.
    #[test]
    fn early_check_gates_backend_modality() {
        let intermediate = single_image_intermediate();

        // Image on SGLang is supported.
        assert!(ensure_backend_supports_modalities(RuntimeType::Sglang, &intermediate).is_ok());

        // Image on MLX is not.
        let err = ensure_backend_supports_modalities(RuntimeType::Mlx, &intermediate).unwrap_err();
        assert_eq!(err.to_string(), "backend mlx does not support image inputs");
    }

    /// Packed inputs reach only an engine that reads them, even from a worker
    /// of another engine that registered after the spec was applied.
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
        /// The role the rule judges in a router of regular workers.
        const REGULAR: WorkerType = WorkerType::Regular;

        /// A gRPC-pipeline worker of `runtime` serving the model, with `labels`.
        fn worker_of(url: &str, runtime: RuntimeType, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
            grpc_worker(url, MODEL, runtime, labels)
        }

        fn worker(url: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
            worker_of(url, RuntimeType::Vllm, labels)
        }

        /// A vLLM gRPC-pipeline worker of `worker_type` serving the model,
        /// with or without a vision encoder by its label: one side of a
        /// disaggregated fleet.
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

        /// The refusal as the client reads it: `(code, message)`.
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

        /// A video to a pool whose every engine takes no video is refused in
        /// preparation, before any byte of the clip is fetched or decoded,
        /// with the code and the sentence worker selection gave after the
        /// decode; an image to the same pool goes on, and so does a video to
        /// an engine that takes it.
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

        /// Default SGLang workers retain the early refusal; only native media
        /// reference workers may fetch and preprocess video at the destination.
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

        /// The sentence is the one worker selection writes for the same pair
        /// after the decode, so a client sees one refusal whichever check
        /// answers; a pool of several engines that take none of a modality
        /// names them all.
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

        /// Audio follows the matrix in preparation as it did at selection,
        /// unless a worker processes media references itself: what its
        /// engine's own processor takes is the reference gates' call.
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

        /// Where the gateway processes every item itself it hands a worker
        /// no reference, so the worker's own media processor takes nothing
        /// off the matrix. vLLM accepts preprocessed audio as well as images,
        /// whether the worker also advertises its own processor or not.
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

        /// A pool of mixed engines where one takes the modality passes
        /// preparation: selection answers for the worker it picks. A model
        /// with no pipeline worker (none registered, or HTTP workers only)
        /// is left to selection as well.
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

        /// The language-model-only rule answers first, so a video to such a
        /// pool keeps the refusal that names the model.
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

        /// Only a pool whose every worker says `supports_vision=false` is
        /// language model only; an absent label keeps today's reading
        /// (capable), and an empty pool is left to worker selection.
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

        /// Packed inputs suit a fleet unless one of its gRPC workers runs an
        /// engine that does not read them; with none registered, worker
        /// selection answers.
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
            // An HTTP worker of the model is outside the gRPC pool.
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

        /// The answers a membership snapshot keeps are read again once the
        /// membership changes: a worker registered after a request has read
        /// them moves each one.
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

        /// A prefill/decode pair is judged by its prefill workers, the side
        /// that takes the pixels. A pair whose prefill workers are all gone
        /// (only decode workers without the encoder are left) refuses no
        /// image request: worker selection answers for the missing role, as
        /// it does for a text request. Prefill workers without the encoder
        /// refuse it whatever the decode workers say, and one prefill worker
        /// with the encoder lets it through.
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

        /// An encode/prefill/decode fleet is judged by its encode workers.
        /// Its prefill and decode workers run without the encoder and say
        /// nothing: with an encode worker that has one the request passes,
        /// with the encode workers all gone it passes on to worker
        /// selection, and with encode workers that have none it is refused.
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
            // The same workers under a pair's rule: the prefill side would
            // take the pixels there, and it has no encoder.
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

        /// The regular workers are judged alone too: a worker of another
        /// role, registered beside them, does not make a pool of regular
        /// workers without the encoder read as capable, nor one with it as
        /// language model only.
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

        /// Media to a language-model-only pool is a 400 naming the modality
        /// and the model; text-only requests and capable pools pass.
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

        /// The label speaks for the vision encoder only: audio to a
        /// language-model-only pool is not the label's refusal (an engine
        /// that takes audio passes with the label on; one that does not gets
        /// the matrix's sentence, as at worker selection), and a request
        /// mixing audio with an image is refused for the image alone.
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
    }
}
