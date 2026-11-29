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

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/capability/tests.rs"]
mod tests;
