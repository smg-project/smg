//! Media-reference forwarding: decide per request whether the router
//! preprocesses media itself or forwards references to a gRPC worker that
//! advertises worker-side processing, and build the wire payload.

use std::{
    borrow::Cow,
    collections::{BTreeSet, HashSet},
    sync::Arc,
};

use axum::response::Response;
use llm_multimodal::{
    data_url::{base64_payload, data_url_payload, data_url_payload_bytes},
    media, ImageDetail, MediaConnectorError, MediaContentPart, MediaErrorCode, Modality,
};
use openai_protocol::worker::MmProcessingMode;
use smg_grpc_client::{common_proto as common, vllm_proto as vllm, MediaItemHints};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    labels::SUPPORTS_VISION_LABEL,
};

use super::{
    capability::{
        runtime_supports_modality, worker_language_model_only, worker_takes_stripped_refs_side,
    },
    config::MultimodalComponents,
    plan::{MediaPlan, PlaceholderTokens},
};
use crate::{
    observability::metrics::Metrics,
    routers::{
        common::{
            pair_index::PdWire,
            placement::{self, PipelinePin, NO_MEDIA_REF_CAPABLE_WORKER_CODE},
            snapshot::{WorkerRegistry, WorkerRegistryExt},
        },
        error,
        grpc::{
            common::stages::{
                encoder_feeds,
                pd_protocol::{EncodeHandoff, PdProtocol},
            },
            context::WorkerSelection,
        },
    },
};

/// Worker label carrying the advertised backend (`GetServerInfo.mm_processor`).
pub(crate) const MM_PROCESSOR_LABEL: &str = "mm_processor";
/// Worker label carrying accepted URL schemes (`GetServerInfo.mm_media_ref_schemes`).
pub(crate) const MM_MEDIA_REF_SCHEMES_LABEL: &str = "mm_media_ref_schemes";
/// Worker label saying the worker applies a media reference's per-item hints
/// (`max_long_side_pixel`, `fps`) itself (`GetServerInfo.mm_item_hints`).
pub(crate) const MM_ITEM_HINTS_LABEL: &str = "mm_item_hints";
/// Worker label saying the worker applies a media reference's per-item
/// `detail` hint itself (`GetServerInfo.mm_item_detail`).
pub(crate) const MM_ITEM_DETAIL_LABEL: &str = "mm_item_detail";
/// The `mm_processor` value of a worker that runs the gateway's own media
/// pipeline in place of the engine's processor. It expands a family's anchor
/// exactly as the gateway would, so a spec's opt-in for the engine's prompt
/// updates (`worker_expandable`) does not bind it; it takes image and video
/// references, never audio.
pub(crate) const GATEWAY_PIPELINE_PROCESSOR: &str = "smg";

/// Where one request's media is fetched and preprocessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MmProcessing {
    Router,
    Worker,
}

impl MmProcessing {
    /// Return the stable metric/log label (`"router"` or `"worker"`).
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Router => "router",
            Self::Worker => "worker",
        }
    }
}

/// Why a request cannot be forwarded as media references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MmRefsError {
    /// A part carries per-item processing hints (the long-side cap, the
    /// sampling rate) that cannot ride to a worker (not every
    /// media-processing worker of the model applies them, or none that does
    /// may take the plan's media), and the router cannot apply them itself:
    /// it has no spec for the model, or the request carries a modality only
    /// the worker processes (audio).
    HintUnsupported,
    /// The plan forwards per-item hints and the workers selection had for it
    /// do not apply them (no candidate did, or the one picked does not): a
    /// worker without the capability would serve the media unsized.
    HintsNotAppliedBySelection,
    /// The plan forwards per-item `detail` and the workers selection had for it
    /// do not apply it (no candidate did, or the one picked does not): a worker
    /// without `mm_item_detail` would ignore or refuse the detail override.
    DetailNotAppliedBySelection,
    /// The model's placeholder anchor is not one the engine's own processor
    /// expands, and the model's workers do not all run the gateway's pipeline.
    ModelNotOptedIn(Modality),
    /// The selected worker runs the engine's own processor, which does not expand
    /// this model's anchor; only a worker running the gateway's pipeline does.
    PipelineWorkerRequired,
    /// The selected worker runs the gateway's own pipeline, which takes no audio.
    PipelineTakesNoAudio,
    /// vLLM does not accept this modality at all.
    ModalityUnsupported(Modality),
    /// A part kind with no reference form (inline bytes or embeddings).
    UnsupportedPart(&'static str),
    /// A reference the request got wrong, refused at the door before any
    /// worker is selected, in the media connector's own words (`cause`): a
    /// url that is empty or begins with whitespace or a control character, a
    /// data URL whose header names no base64 payload or whose payload is
    /// empty, an inline part whose media type is not one `type/subtype` pair
    /// or whose payload itself opens with a data URL header. The request's
    /// own fault, under the code the router-side pipeline answers invalid
    /// media with (`invalid_multimodal_request`); the media type read has no
    /// router-side counterpart (see `check_forwarded_references`).
    InvalidReference { index: usize, cause: String },
    /// An inline `data:` payload above the router's byte cap.
    RefTooLarge {
        index: usize,
        bytes: usize,
        limit: usize,
    },
    /// The selected worker does not fetch this URL scheme.
    SchemeNotAccepted { scheme: String, accepted: String },
    /// EPD encode workers never process references.
    EncodeNotSupported,
    /// A selected worker does not advertise worker-side processing.
    WorkerNotCapable,
    /// The model has no registry spec, so the router cannot process its media
    /// itself, and the placement did not give it a worker that does.
    RouterSpecMissing,
    /// The model has registered workers and none of them processes media
    /// references, under the placement that forwards every request's media
    /// to the worker (`--mm-processing worker`). A verdict over the fleet,
    /// not a fault of the request: a terminal 503 ([`Self::into_response`]).
    NoCapableWorker { model: String, workers: usize },
}

impl MmRefsError {
    /// Stable error code for the HTTP response body.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::HintUnsupported
            | Self::HintsNotAppliedBySelection
            | Self::DetailNotAppliedBySelection => "multimodal_hint_unsupported_in_worker_mode",
            Self::ModelNotOptedIn(_) | Self::PipelineWorkerRequired => {
                "multimodal_worker_processing_unsupported_model"
            }
            Self::ModalityUnsupported(_)
            | Self::UnsupportedPart(_)
            | Self::PipelineTakesNoAudio => "multimodal_not_supported",
            Self::InvalidReference { .. } => MediaErrorCode::InvalidRequest.as_str(),
            Self::RefTooLarge { .. } => "media_ref_too_large",
            Self::SchemeNotAccepted { .. } => "media_ref_scheme_not_accepted",
            Self::EncodeNotSupported | Self::WorkerNotCapable | Self::RouterSpecMissing => {
                "multimodal_not_supported"
            }
            Self::NoCapableWorker { .. } => NO_MEDIA_REF_CAPABLE_WORKER_CODE,
        }
    }

    /// The client's response: a fault of the request is a 400 under the
    /// variant's code; the fleet verdict ([`Self::NoCapableWorker`]) is the
    /// 503 worker selection has always answered that condition with
    /// ([`placement::no_media_ref_capable_worker`]), terminal for the retry
    /// layer and reported once, rate-limited, like the pool's other refusals.
    pub(crate) fn into_response(self) -> Response {
        let code = self.code();
        let message = self.to_string();
        match self {
            Self::NoCapableWorker { .. } => placement::no_media_ref_capable_worker(message),
            _ => error::bad_request(code, message),
        }
    }
}

impl std::fmt::Display for MmRefsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HintUnsupported => f.write_str(
                "per-item media hints (max_long_side_pixel, fps) cannot be forwarded to a worker, \
                 and the router cannot apply them itself: it has no media spec for this model, \
                 or an item is of a modality only the worker processes",
            ),
            Self::HintsNotAppliedBySelection => write!(
                f,
                "a worker selection had for this request does not apply per-item media \
                 hints (max_long_side_pixel, fps); only a vLLM worker that advertises \
                 {MM_ITEM_HINTS_LABEL} (--mm-processor {GATEWAY_PIPELINE_PROCESSOR} on the Rust \
                 servicer) takes them"
            ),
            Self::DetailNotAppliedBySelection => write!(
                f,
                "a worker selection had for this request does not apply per-item media \
                 detail hints; only a vLLM worker that advertises {MM_ITEM_DETAIL_LABEL} \
                 (--mm-processor {GATEWAY_PIPELINE_PROCESSOR} on the Rust servicer) takes them"
            ),
            Self::ModelNotOptedIn(modality) => write!(
                f,
                "this model's {modality} placeholder is not expandable by a vLLM worker running \
                 the engine's own processor; workers running the gateway's own pipeline \
                 (mm_processor={GATEWAY_PIPELINE_PROCESSOR}) expand it, when every \
                 media-processing worker of the model is one"
            ),
            Self::PipelineWorkerRequired => write!(
                f,
                "the selected worker runs the engine's own processor, which does not expand this \
                 model's placeholder; only a worker running the gateway's own pipeline \
                 (mm_processor={GATEWAY_PIPELINE_PROCESSOR}) takes this model's media"
            ),
            Self::PipelineTakesNoAudio => write!(
                f,
                "the selected worker runs the gateway's own pipeline \
                 (mm_processor={GATEWAY_PIPELINE_PROCESSOR}), which takes image and video \
                 references, not audio; a worker with --mm-processor inprocess or redis \
                 processes audio with the engine's own processor"
            ),
            Self::ModalityUnsupported(modality) => {
                write!(f, "vLLM workers do not accept {modality} inputs")
            }
            Self::UnsupportedPart(kind) => {
                write!(f, "{kind} cannot be forwarded as a media reference")
            }
            Self::InvalidReference { index, cause } => write!(f, "media item {index}: {cause}"),
            Self::RefTooLarge {
                index,
                bytes,
                limit,
            } => write!(
                f,
                "media item {index}: inline payload is {bytes} bytes, above the {limit}-byte cap"
            ),
            Self::SchemeNotAccepted { scheme, accepted } => {
                write!(
                    f,
                    "the selected worker does not fetch '{scheme}' URLs (accepts: {accepted})"
                )?;
                // The remedy is the refused scheme's own: a file URL needs the
                // worker's local-media flag; any other scheme, the empty one of
                // a bare path or a port-less host written without a scheme
                // included, has none to name beyond the accepted list.
                if scheme == "file" {
                    f.write_str("; file:// needs --allowed-local-media-path on the worker")?;
                }
                Ok(())
            }
            Self::EncodeNotSupported => f.write_str(
                "media references cannot be routed through encode workers (encode-prefill-decode \
                 pipeline); run the router with --mm-processing auto or router",
            ),
            Self::WorkerNotCapable => f.write_str(
                "the selected worker does not advertise worker-side multimodal processing",
            ),
            Self::RouterSpecMissing => f.write_str(
                "the router has no media spec for this model's family and cannot process its \
                 media itself; a vLLM worker with --mm-processor inprocess|redis processes it \
                 under --mm-processing worker (or auto, when every worker of the model does and \
                 none is an encode worker: media references never travel on the \
                 encode-prefill-decode pipeline, so that pipeline serves no media the router \
                 cannot process)",
            ),
            Self::NoCapableWorker { model, workers } => write!(
                f,
                "model '{model}' has {workers} registered worker(s) and none processes media \
                 references (no worker advertises an mm_processor), so under --mm-processing \
                 worker its requests that forward media references cannot be served: start the \
                 workers with worker-side media processing, or run the router with \
                 --mm-processing auto or router"
            ),
        }
    }
}

/// Whether `worker` can fetch and process media references itself.
pub(crate) fn worker_accepts_media_refs(worker: &dyn Worker) -> bool {
    let spec = &worker.metadata().spec;
    *worker.connection_mode() == ConnectionMode::Grpc
        && spec
            .labels
            .get(MM_PROCESSOR_LABEL)
            .is_some_and(|value| match spec.runtime_type {
                RuntimeType::Vllm => !value.is_empty(),
                RuntimeType::Sglang => value
                    .trim()
                    .eq_ignore_ascii_case(GATEWAY_PIPELINE_PROCESSOR),
                _ => false,
            })
}

pub(crate) fn worker_supports_ec_transfer(worker: &dyn Worker) -> bool {
    worker
        .metadata()
        .spec
        .labels
        .get("supports_ec_transfer")
        .is_some_and(|value| value == "true")
}

/// Whether `worker` processes media references with the gateway's own
/// pipeline ([`GATEWAY_PIPELINE_PROCESSOR`]) rather than the engine's.
pub(crate) fn worker_runs_gateway_pipeline(worker: &dyn Worker) -> bool {
    worker_accepts_media_refs(worker)
        && worker
            .metadata()
            .spec
            .labels
            .get(MM_PROCESSOR_LABEL)
            .is_some_and(|value| {
                value
                    .trim()
                    .eq_ignore_ascii_case(GATEWAY_PIPELINE_PROCESSOR)
            })
}

/// Whether the plan carries a modality whose anchor only the gateway's own
/// pipeline expands: the model has a spec, and that modality is not opted in
/// for the engine's prompt updates. Such a request is placed only on workers
/// that run the pipeline ([`worker_runs_gateway_pipeline`]); a model without
/// a spec renders the engine's own placeholders and needs no pin.
fn plan_needs_gateway_pipeline(plan: &MediaPlan, placeholders: &PlaceholderTokens) -> bool {
    !placeholders.is_worker_only()
        && plan
            .modalities()
            .iter()
            .any(|&modality| !placeholders.worker_expandable(modality))
}

/// The workers of `workers` that forwarded media references actually reach:
/// on an EPD router (`components.pixels_go_to == WorkerType::Encode`) whose
/// pool has encode workers, references only ever reach `WorkerType::Encode`
/// (prefill and decode workers consume the encoder's identity, not the raw
/// references — e.g. a vLLM EC-consumer prefill that also advertises
/// `mm_processor=inprocess`); otherwise every worker in `workers`.
fn ref_target_workers<'a>(
    components: &MultimodalComponents,
    workers: &'a [Arc<dyn Worker>],
) -> impl Iterator<Item = &'a Arc<dyn Worker>> {
    let epd_encoders_only =
        components.pixels_go_to == WorkerType::Encode && pool_has_encode_worker(workers.iter());
    workers
        .iter()
        .filter(move |worker| !epd_encoders_only || *worker.worker_type() == WorkerType::Encode)
}

/// Whether the model's workers that process media references all run the
/// gateway's own pipeline (and there is at least one): then a family without
/// the engine-side opt-in forwards to them. Uses [`ref_target_workers`] so EPD
/// pools judge the encode workers references actually reach, matching
/// [`fleet_applies_media_hints`] and [`ensure_selection_supports_media_refs`].
fn fleet_runs_gateway_pipeline(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
) -> bool {
    let workers = registry.get_by_model(model_id);
    let mut capable = ref_target_workers(components, &workers)
        .filter(|worker| worker_accepts_media_refs(worker.as_ref()))
        .peekable();
    capable.peek().is_some() && capable.all(|worker| worker_runs_gateway_pipeline(worker.as_ref()))
}

/// Whether `worker` is on the side of `pin`: running the gateway's own
/// pipeline for [`PipelinePin::Only`], not running it for
/// [`PipelinePin::Never`], anything for [`PipelinePin::Any`].
pub(crate) fn pipeline_admits(pin: PipelinePin, worker: &dyn Worker) -> bool {
    match pin {
        PipelinePin::Any => true,
        PipelinePin::Only => worker_runs_gateway_pipeline(worker),
        PipelinePin::Never => !worker_runs_gateway_pipeline(worker),
    }
}

/// Whether `worker` applies a media reference's per-item hints itself
/// ([`MM_ITEM_HINTS_LABEL`] `"true"`). A vLLM worker alone: the SGLang wire
/// carries a reference's URL and nothing else, so an SGLang worker never
/// applies them, whatever it advertises. A hinted reference goes only to a
/// worker that applies hints: by the fleet verdict in preparation
/// ([`resolve_mm_processing_for`]), by the candidates of every selection and by
/// the check after it ([`ensure_selection_supports_media_refs`]).
pub(crate) fn worker_applies_hints(worker: &dyn Worker) -> bool {
    let spec = &worker.metadata().spec;
    spec.runtime_type == RuntimeType::Vllm
        && spec
            .labels
            .get(MM_ITEM_HINTS_LABEL)
            .is_some_and(|value| value == "true")
}

/// Whether `worker` applies a `vllm::MediaRef`'s per-item `detail` hint itself
/// ([`MM_ITEM_DETAIL_LABEL`] `"true"`). A vLLM worker alone: the SGLang
/// scheduler wire carries no detail field on direct references, so an SGLang
/// regular/PD worker never applies `MediaRef.detail`, whatever it advertises.
pub(crate) fn worker_applies_detail(worker: &dyn Worker) -> bool {
    let spec = &worker.metadata().spec;
    spec.runtime_type == RuntimeType::Vllm
        && spec
            .labels
            .get(MM_ITEM_DETAIL_LABEL)
            .is_some_and(|value| value == "true")
}

/// Whether `worker` is an encode worker using the prepared-input wire (SGLang
/// Managed EPD), which carries image and video `detail` natively in
/// `sglang_encoder.proto` (`ImageOption.detail`) rather than via vLLM's
/// `MediaRef.detail`.
fn worker_handles_detail_via_prepared_input(worker: &dyn Worker) -> bool {
    *worker.worker_type() == WorkerType::Encode
        && PdProtocol::encode_handoff(worker.metadata().spec.runtime_type)
            == Some(EncodeHandoff::PreparedInput)
}

/// Whether `worker` can honor a forwarded plan's per-item `detail` override:
/// a vLLM worker advertising [`MM_ITEM_DETAIL_LABEL`] `"true"`, or an encode
/// worker on the prepared-input wire (`ImageOption.detail`).
pub(crate) fn worker_takes_item_detail(worker: &dyn Worker) -> bool {
    worker_applies_detail(worker) || worker_handles_detail_via_prepared_input(worker)
}

/// Whether the model's workers that process media references all apply the
/// requested per-item capabilities (`needs_hints` for `max_long_side_pixel` /
/// `fps`, `needs_detail` for non-`auto` `detail`), and at least one of them is
/// on the side of the plan's pipeline pin (`pin`, see
/// [`media_refs_pipeline_pin`]). Uses [`ref_target_workers`] so on an EPD
/// router whose pool has encode workers, non-encode workers (such as a vLLM
/// EC-consumer prefill that also advertises `mm_processor=inprocess`) are
/// skipped, matching [`fleet_runs_gateway_pipeline`], `Auto`'s `push_encode`
/// check, and `ensure_selection_supports_media_refs`. A plan no such worker
/// may take (audio, which the gateway's own pipeline does not take) keeps the
/// router's pipeline. A plan pinned to that pipeline ([`PipelinePin::Only`])
/// needs every one of them on it, as the forward branch does
/// ([`fleet_runs_gateway_pipeline`]): a fleet with a worker off it would
/// refuse the family the router serves. Every registered worker counts,
/// healthy or not, so a health flap never flips a model between placements
/// request to request.
fn fleet_applies_media_hints(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
    pin: PipelinePin,
    needs_hints: bool,
    needs_detail: bool,
) -> bool {
    let workers = registry.get_by_model(model_id);
    let mut admitted = false;
    for worker in ref_target_workers(components, &workers) {
        if !worker_accepts_media_refs(worker.as_ref()) {
            continue;
        }
        let on_side = pipeline_admits(pin, worker.as_ref());
        if (needs_hints && !worker_applies_hints(worker.as_ref()))
            || (needs_detail && !worker_takes_item_detail(worker.as_ref()))
            || (pin == PipelinePin::Only && !on_side)
        {
            return false;
        }
        admitted |= on_side;
    }
    admitted
}

/// Whether an encode worker's handoff carries media references
/// (`PreparedInput`, or `Push` with `supports_ec_transfer`).
fn encoder_takes_ref_handoff(worker: &dyn Worker) -> bool {
    match PdProtocol::encode_handoff(worker.metadata().spec.runtime_type) {
        Some(EncodeHandoff::PreparedInput) => true,
        Some(EncodeHandoff::Push) => worker_supports_ec_transfer(worker),
        Some(EncodeHandoff::Rendezvous) | None => false,
    }
}

/// Whether at least one routable candidate in the serving router's selection
/// pool (`components.pixels_go_to`) — a regular worker, a compatible
/// prefill/decode pair in the gRPC [`PdPairIndex`](crate::routers::common::pair_index::PdPairIndex),
/// or an encode worker with a forwardable handoff feeding a compatible PD pair
/// — can apply image or video `MediaRef.detail` under `pin` (and is not
/// language-model-only, since `detail` applies only to image and video inputs).
///
/// Used when neither the router (`!router_serves`) nor every worker in the
/// fleet can apply `detail`: if a capable worker or compatible pair exists in
/// the router's own selection pool, the gateway preserves `detail`
/// (`detail_steered`) so selection steers the request to it rather than
/// discarding the override.
fn fleet_has_any_detail_worker(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
    pin: PipelinePin,
) -> bool {
    let workers = registry.get_by_model(model_id);
    let capable = |w: &dyn Worker| {
        worker_accepts_media_refs(w)
            && pipeline_admits(pin, w)
            && worker_takes_item_detail(w)
            && !worker_language_model_only(w)
    };
    match components.pixels_go_to {
        WorkerType::Encode => {
            let capable_encoders: Vec<&dyn Worker> = workers
                .iter()
                .map(Arc::as_ref)
                .filter(|w| {
                    *w.worker_type() == WorkerType::Encode
                        && encoder_takes_ref_handoff(*w)
                        && capable(*w)
                })
                .collect();
            if capable_encoders.is_empty() {
                return false;
            }
            let snapshot = registry.get_routing_snapshot(model_id);
            let pairs = snapshot.pd_pairs(PdWire::Grpc, components.pd_pairing_mode());
            pairs
                .prefill
                .iter()
                .zip(pairs.partners.iter())
                .any(|(prefill, decodes)| {
                    capable_encoders
                        .iter()
                        .any(|e| encoder_feeds(*e, prefill.as_ref()))
                        && decodes.iter().any(|decode| {
                            capable_encoders
                                .iter()
                                .any(|e| encoder_feeds(*e, decode.as_ref()))
                        })
                })
        }
        WorkerType::Prefill | WorkerType::Decode => {
            let snapshot = registry.get_routing_snapshot(model_id);
            let pairs = snapshot.pd_pairs(PdWire::Grpc, components.pd_pairing_mode());
            pairs
                .prefill
                .iter()
                .zip(pairs.partners.iter())
                .any(|(prefill, decodes)| {
                    capable(prefill.as_ref())
                        && decodes.iter().any(|decode| capable(decode.as_ref()))
                })
        }
        WorkerType::Regular => workers
            .iter()
            .any(|w| *w.worker_type() == WorkerType::Regular && capable(w.as_ref())),
    }
}

/// Whether `worker` runs an engine with a vision encoder (`supports_vision`
/// `"true"`, see [`SUPPORTS_VISION_LABEL`]) on the gRPC pipeline and does not
/// process media references: under worker-side placement no image or video
/// ever reaches it. A worker without the label is unknown, never this.
fn vision_worker_without_media_processing(worker: &dyn Worker) -> bool {
    worker.connection_mode().uses_grpc_pipeline()
        && worker
            .metadata()
            .spec
            .labels
            .get(SUPPORTS_VISION_LABEL)
            .is_some_and(|value| value == "true")
        && !worker_accepts_media_refs(worker)
}

/// Whether `workers` hold an encode worker, so their model runs the
/// encode-prefill-decode pipeline: media references never travel on it,
/// whatever its workers advertise. Under `--mm-processing auto` such a pool
/// resolves to router-side processing; under `worker`, selection refuses the
/// references with the request's own 400 (`EncodeNotSupported`), which names
/// the fix that applies there (`--mm-processing auto` or `router`). Such a
/// model is neither refused in preparation nor named as waiting for a
/// media-capable worker (readiness, the registration warning): a capable
/// worker changes nothing for it.
fn pool_has_encode_worker<'a>(workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>) -> bool {
    workers
        .into_iter()
        .any(|worker| matches!(worker.worker_type(), WorkerType::Encode))
}

/// Whether `pool` holds a worker that processes media references
/// ([`worker_accepts_media_refs`]): under worker-side placement the model's
/// forwarded media has a worker to go to, and selection picks it.
pub(crate) fn pool_processes_media_refs<'a>(
    pool: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
) -> bool {
    pool.into_iter()
        .any(|worker| worker_accepts_media_refs(worker.as_ref()))
}

/// Whether registering `worker` under worker-side placement is said in the
/// log: a vision worker that does not process media references
/// ([`vision_worker_without_media_processing`]) of a model that is not on the
/// encode-prefill-decode pipeline (`pool`: the model's registered workers and
/// the ones registering with it, see [`pool_has_encode_worker`]).
pub(crate) fn registration_lacks_media_processing<'a>(
    worker: &dyn Worker,
    pool: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
) -> bool {
    vision_worker_without_media_processing(worker) && !pool_has_encode_worker(pool)
}

/// The models among `workers` whose requests that forward media references
/// worker-side placement cannot serve: a model with a worker that reports a
/// vision encoder and no worker that processes media references, judged over
/// every registered worker (healthy or not: the capability is configuration).
/// What `/readiness` names in its ready body, sorted for a stable line and
/// body. Empty under any other placement: `auto` processes such a model's media
/// on the router, `router` always does. A model with an encode worker is never
/// named: on the encode-prefill-decode pipeline references are refused whatever
/// its workers advertise ([`pool_has_encode_worker`]), so a capable worker
/// would change nothing for it.
pub(crate) fn models_without_media_processing(
    processing: MmProcessingMode,
    workers: &[Arc<dyn Worker>],
) -> Vec<String> {
    if processing != MmProcessingMode::Worker {
        return Vec::new();
    }
    let mut vision_only = BTreeSet::new();
    let mut capable = HashSet::new();
    let mut encode_prefill_decode = HashSet::new();
    for worker in workers {
        if matches!(worker.worker_type(), WorkerType::Encode) {
            encode_prefill_decode.insert(worker.model_id());
        } else if worker_accepts_media_refs(worker.as_ref()) {
            capable.insert(worker.model_id());
        } else if vision_worker_without_media_processing(worker.as_ref()) {
            vision_only.insert(worker.model_id());
        }
    }
    vision_only
        .into_iter()
        .filter(|model| !capable.contains(model) && !encode_prefill_decode.contains(model))
        .map(str::to_string)
        .collect()
}

/// URL schemes `worker` advertised; empty when it advertised none.
fn worker_media_ref_schemes(worker: &dyn Worker) -> HashSet<String> {
    worker
        .metadata()
        .spec
        .labels
        .get(MM_MEDIA_REF_SCHEMES_LABEL)
        .map(|value| {
            value
                .split(',')
                .map(|scheme| scheme.trim().to_ascii_lowercase())
                .filter(|scheme| !scheme.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Whether a worker can expand every anchor of `plan`: the engine's own
/// processor expands the modalities the spec opted in; a fleet whose
/// media-processing workers all run the gateway's own pipeline
/// (`pipeline_fleet`) expands any spec's image or video anchor, as the
/// gateway would, and no audio anchor at all (the pipeline takes no audio).
fn ensure_worker_expandable(
    plan: &MediaPlan,
    placeholders: &PlaceholderTokens,
    pipeline_fleet: bool,
) -> Result<(), MmRefsError> {
    for &modality in plan.modalities() {
        // Audio uses the native worker processor; preprocessed audio tensors
        // remain unsupported on vLLM's separate router-processing path.
        if modality != Modality::Audio && !runtime_supports_modality(RuntimeType::Vllm, modality) {
            return Err(MmRefsError::ModalityUnsupported(modality));
        }
        let pipeline_expands = pipeline_fleet && modality != Modality::Audio;
        if !placeholders.worker_expandable(modality) && !pipeline_expands {
            return Err(MmRefsError::ModelNotOptedIn(modality));
        }
    }
    Ok(())
}

/// Which of the workers that process references may take a forwarded plan:
/// only those running the gateway's own pipeline when an anchor needs it
/// ([`plan_needs_gateway_pipeline`]), never those when the plan carries
/// audio (the pipeline takes none), either otherwise. Set in preparation,
/// read by selection and by the retry pin.
pub(crate) fn media_refs_pipeline_pin(
    plan: &MediaPlan,
    placeholders: &PlaceholderTokens,
) -> PipelinePin {
    if plan_needs_gateway_pipeline(plan, placeholders) {
        PipelinePin::Only
    } else if plan.modalities().contains(&Modality::Audio) {
        PipelinePin::Never
    } else {
        PipelinePin::Any
    }
}

/// Whether the router's own pipeline can serve `plan` for a vLLM worker: it has
/// a spec for the model, and every modality is one it preprocesses for that
/// runtime (audio is the worker's own processor's alone). Checked before the
/// hint fallback, so a request the pipeline would refuse at worker selection
/// keeps the cheap refusal instead of a fetch and a decode first.
fn router_serves(plan: &MediaPlan, placeholders: &PlaceholderTokens) -> bool {
    !placeholders.is_worker_only()
        && plan
            .modalities()
            .iter()
            .all(|&modality| runtime_supports_modality(RuntimeType::Vllm, modality))
}

/// Under worker-side placement, a model whose registered workers include none
/// that processes media references cannot serve a forwarded request whichever
/// worker selection would pick: refused here, in preparation, before the
/// request is weighed against any worker and ahead of the selection stage's
/// own refusal of the condition (its backstop for a pool that changed in
/// between). Every registered worker counts, healthy or not, as under `auto`:
/// the capability is configuration, not health. A model with no worker at all
/// is left to selection, which answers for it (the 404 of a model nobody
/// serves, or the disaggregated side that is missing). So is a pool with an
/// encode worker, the encode-prefill-decode pipeline: media references never
/// travel on it whatever its workers advertise, and selection refuses them
/// with the request's own 400 (`EncodeNotSupported`), which names the fix
/// that applies there (`--mm-processing auto` or `router`, not a worker-side
/// processor).
fn ensure_fleet_processes_media_refs(
    registry: &WorkerRegistry,
    model_id: &str,
) -> Result<(), MmRefsError> {
    let workers = registry.get_by_model(model_id);
    if workers.is_empty()
        || pool_has_encode_worker(workers.iter())
        || pool_processes_media_refs(workers.iter())
    {
        return Ok(());
    }
    Err(MmRefsError::NoCapableWorker {
        model: model_id.to_string(),
        workers: workers.len(),
    })
}

/// Decide where this request's media is processed. Runs in preparation, before
/// worker selection, so `auto` consults every registered worker of the model,
/// and `worker` refuses a model none of whose workers can take the request
/// ([`ensure_fleet_processes_media_refs`]). `pins_sglang` is a request that
/// can run on SGLang alone (`RequestType::pins_sglang`): its hints stay with
/// the router, as no SGLang worker applies them.
///
/// When a request sets only `detail` (no sizing hints), the worker fleet does
/// not advertise `mm_item_detail`, and the router cannot preprocess the plan
/// either (for example, a worker-only model with no gateway media spec, or a
/// request carrying audio), this keeps forwarding to the worker without
/// `detail` (`plan.clear_detail()`) instead of refusing traffic that neither
/// side can apply `detail` to.
pub(crate) fn resolve_mm_processing_for(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
    plan: &mut MediaPlan,
    placeholders: &PlaceholderTokens,
    pins_sglang: bool,
) -> Result<MmProcessing, MmRefsError> {
    let mut drop_detail = false;
    // Only families whose spec resizes source media by `detail` (e.g.
    // MiniMax-M3) and worker-only models (where no router spec exists) need
    // `detail` preserved on the wire; known-spec non-resizing families ignore
    // `detail` on both the router and worker pipelines.
    let detail_relevant = placeholders.resizes_source_images() || placeholders.is_worker_only();
    let (resolved, reason) = match components.processing {
        MmProcessingMode::Router => (MmProcessing::Router, "config"),
        MmProcessingMode::Worker => {
            let mut hints = plan_carries_hints(plan)?;
            hints.detail &= detail_relevant;
            let hinted = hints.any();
            // Per-item hints (`max_long_side_pixel`, `fps`) and non-`auto`
            // `detail` (for detail-resizing families and worker-only models)
            // ride the references to a fleet whose media-processing workers
            // all advertise the required capability (`mm_item_hints` /
            // `mm_item_detail`, or `PreparedInput` for unhinted `detail`).
            // Otherwise they stay on the router's own pipeline (`hint_fallback`
            // when sizing hints triggered fallback, `detail_fallback` when
            // `detail` alone did), so older or engine-processor workers never
            // silently drop `detail` or serve media unsized. When the router
            // cannot serve the plan either (`!router_serves`), sizing hints
            // are refused, while a detail-only request keeps `detail` whenever
            // a mixed fleet has a capable worker/pair for selection to steer
            // to (`detail_steered`), and otherwise forwards without `detail`
            // (`detail_dropped`) so worker-only models stay servable on
            // `inprocess`/`redis` fleets. Requests pinned to SGLang also stay
            // on the router when the router can serve them.
            let pin = media_refs_pipeline_pin(plan, placeholders);
            if hinted
                && (pins_sglang
                    || !fleet_applies_media_hints(
                        components,
                        registry,
                        model_id,
                        pin,
                        hints.sizing,
                        hints.detail,
                    ))
            {
                if router_serves(plan, placeholders) {
                    let sizing_fallback = hints.sizing
                        && (pins_sglang
                            || !fleet_applies_media_hints(
                                components, registry, model_id, pin, true, false,
                            ));
                    (
                        MmProcessing::Router,
                        if sizing_fallback {
                            "hint_fallback"
                        } else {
                            "detail_fallback"
                        },
                    )
                } else if hints.sizing {
                    return Err(MmRefsError::HintUnsupported);
                } else {
                    let pipeline_fleet = plan_needs_gateway_pipeline(plan, placeholders)
                        && fleet_runs_gateway_pipeline(components, registry, model_id);
                    ensure_worker_expandable(plan, placeholders, pipeline_fleet)?;
                    ensure_fleet_processes_media_refs(registry, model_id)?;
                    if !pins_sglang
                        && fleet_has_any_detail_worker(components, registry, model_id, pin)
                    {
                        (MmProcessing::Worker, "detail_steered")
                    } else {
                        drop_detail = true;
                        (MmProcessing::Worker, "detail_dropped")
                    }
                }
            } else {
                // A family the engine's processor does not expand still
                // forwards when every media-processing worker of the model
                // runs the gateway's own pipeline; selection then places the
                // request on those workers only.
                let pipeline_fleet = plan_needs_gateway_pipeline(plan, placeholders)
                    && fleet_runs_gateway_pipeline(components, registry, model_id);
                ensure_worker_expandable(plan, placeholders, pipeline_fleet)?;
                ensure_fleet_processes_media_refs(registry, model_id)?;
                (
                    MmProcessing::Worker,
                    if hinted {
                        "hints_forwarded"
                    } else if pipeline_fleet {
                        "pipeline_workers"
                    } else {
                        "config"
                    },
                )
            }
        }
        MmProcessingMode::Auto => {
            if plan.is_forwardable() {
                let needs_detail = detail_relevant && plan_has_detail(plan);
                // Every registered worker, healthy or not: a health flap must
                // not flip a model between modes request to request.
                let workers = registry.get_by_model(model_id);
                // An encode pool whose encoders take references under a
                // push handoff processes them itself; its prefill/decode
                // workers consume the identity and need no media processor.
                let epd = pool_has_encode_worker(workers.iter());
                let is_uniform = |require_detail: bool| {
                    let push_encode = epd
                        && (!require_detail || components.pixels_go_to == WorkerType::Encode)
                        && workers
                            .iter()
                            .filter(|worker| *worker.worker_type() == WorkerType::Encode)
                            .all(|worker| {
                                encoder_takes_ref_handoff(worker.as_ref())
                                    && worker_accepts_media_refs(worker.as_ref())
                                    && (!require_detail
                                        || (worker_takes_item_detail(worker.as_ref())
                                            && !worker_language_model_only(worker.as_ref())))
                            });
                    push_encode
                        || (!workers.is_empty()
                            && !epd
                            && (!require_detail || !pins_sglang)
                            && workers.iter().all(|worker| {
                                worker_accepts_media_refs(worker.as_ref())
                                    && (!require_detail || worker_applies_detail(worker.as_ref()))
                            }))
                };
                let fleet_uniform = is_uniform(false);
                let uniform_with_detail = if needs_detail {
                    is_uniform(true)
                } else {
                    fleet_uniform
                };
                let mut mixed_detail_forward = false;
                if !uniform_with_detail
                    && needs_detail
                    && !router_serves(plan, placeholders)
                    && fleet_uniform
                {
                    let pin = media_refs_pipeline_pin(plan, placeholders);
                    if !pins_sglang
                        && fleet_has_any_detail_worker(components, registry, model_id, pin)
                    {
                        mixed_detail_forward = true;
                    } else {
                        drop_detail = true;
                    }
                }
                let uniform = uniform_with_detail || mixed_detail_forward || drop_detail;
                // The gateway's own pipeline on every worker references reach
                // expands any spec's anchor; a fleet mixing it with the
                // engine's processors keeps the spec's opt-in.
                let pipeline_fleet = plan_needs_gateway_pipeline(plan, placeholders)
                    && uniform
                    && ref_target_workers(components, &workers)
                        .all(|worker| worker_runs_gateway_pipeline(worker.as_ref()));
                if ensure_worker_expandable(plan, placeholders, pipeline_fleet).is_err() {
                    drop_detail = false;
                    (MmProcessing::Router, "model_not_opted_in")
                } else if workers.is_empty() {
                    drop_detail = false;
                    (MmProcessing::Router, "auto_none")
                } else if uniform {
                    (
                        MmProcessing::Worker,
                        if drop_detail {
                            "detail_dropped"
                        } else if mixed_detail_forward {
                            "detail_steered"
                        } else if pipeline_fleet {
                            "auto_pipeline"
                        } else {
                            "auto_uniform"
                        },
                    )
                } else if needs_detail && fleet_uniform {
                    (MmProcessing::Router, "detail_fallback")
                } else if epd {
                    (MmProcessing::Router, "auto_epd")
                } else {
                    (MmProcessing::Router, "auto_mixed")
                }
            } else {
                (MmProcessing::Router, "plan_not_forwardable")
            }
        }
    };

    // Intentional backwards-compatibility fallback (not a silent failure):
    // reached only when neither the router (`!router_serves`, e.g. worker-only
    // models with no gateway media spec or audio-carrying plans) nor any
    // routable worker or compatible PD pair (`!fleet_has_any_detail_worker`)
    // can apply `detail`. Many OpenAI SDK callers send `detail: "high"` by
    // default, and vLLM's `inprocess`/`redis` processors ignore `detail`, so
    // returning 400 here would break existing traffic under default `auto`
    // placement. The drop is explicitly metered via
    // `smg_mm_processing_total{reason="detail_dropped"}` and documented in
    // `grpc_servicer/README.md`.
    if drop_detail {
        tracing::debug!(
            model = model_id,
            "Dropping per-item media detail because neither the router nor the worker fleet can apply it"
        );
        plan.clear_detail();
    } else if resolved == MmProcessing::Worker && !detail_relevant && plan_has_detail(plan) {
        // Known-spec families with `!resizes_source_images()` ignore `detail`
        // on both router and worker pipelines. Omit it from `MediaRef` so
        // `inprocess`/`redis`/older workers never refuse the reference and
        // selection does not demand `mm_item_detail`.
        plan.clear_detail();
    }

    if resolved == MmProcessing::Worker {
        // The references a worker would be handed, read once at the door:
        // a shape no engine serves is refused here, in the connector's
        // words, before a worker is selected.
        check_forwarded_references(plan)?;
    }

    if resolved == MmProcessing::Router && placeholders.is_worker_only() {
        // No spec: the router has nothing to process the media with.
        return Err(MmRefsError::RouterSpecMissing);
    }

    // Where a model's media is processed is worker configuration, reported in
    // the worker's labels and countable on this metric. It is not a per-request
    // event, so it is not logged as one.
    Metrics::record_mm_processing(
        registry.metric_model_label(model_id),
        resolved.as_str(),
        reason,
    );
    Ok(resolved)
}

/// Post-selection check: every worker the references can reach must accept
/// them, and every URL scheme in the plan must be one every such worker that
/// advertised schemes fetches (the prefill worker processes them; the decode
/// worker does too whenever the identity relay does not apply, as with n>1,
/// but never when `refs_stripped_decode` and the decode worker is a vLLM
/// language-model-only one: that side is served the prefill's media identity,
/// stripped to text and content hashes, so no reference reaches it). A plan
/// pinned to the gateway's own pipeline (`pin`, see
/// [`media_refs_pipeline_pin`]) needs every worker on that pipeline, and a
/// worker on it takes no audio; selection draws its candidates by the same
/// pin, so this is the backstop.
/// A plan that forwards per-item hints needs every such worker to apply them
/// ([`worker_applies_hints`]): selection draws its candidates by that too, and
/// this is the backstop for a pool that changed after the fleet verdict of
/// preparation, since a worker without the capability would serve the media
/// unsized.
pub(crate) fn ensure_selection_supports_media_refs(
    workers: &WorkerSelection,
    plan: &MediaPlan,
    pin: PipelinePin,
    refs_stripped_decode: bool,
) -> Result<(), MmRefsError> {
    let needs_pipeline = pin == PipelinePin::Only;
    let workers: Vec<&dyn Worker> = match workers {
        WorkerSelection::Single { worker } => vec![&**worker],
        WorkerSelection::Disaggregated {
            encode_assignments: Some(assignments),
            ..
        } if !assignments.is_empty() => assignments
            .iter()
            .map(|assignment| assignment.worker.as_ref())
            .collect(),
        WorkerSelection::Disaggregated {
            prefill, decode, ..
        } => {
            if refs_stripped_decode && worker_takes_stripped_refs_side(&**decode) {
                vec![prefill.as_ref()]
            } else {
                vec![prefill.as_ref(), &**decode]
            }
        }
    };
    if !workers
        .iter()
        .all(|worker| worker_accepts_media_refs(*worker))
    {
        return Err(MmRefsError::WorkerNotCapable);
    }
    if plan_has_hints(plan) && !workers.iter().all(|worker| worker_applies_hints(*worker)) {
        return Err(MmRefsError::HintsNotAppliedBySelection);
    }
    if plan_has_detail(plan)
        && !workers
            .iter()
            .all(|worker| worker_takes_item_detail(*worker))
    {
        return Err(MmRefsError::DetailNotAppliedBySelection);
    }
    let carries_audio = plan.modalities().contains(&Modality::Audio);
    for worker in &workers {
        let pipeline = worker_runs_gateway_pipeline(*worker);
        if needs_pipeline && !pipeline {
            return Err(MmRefsError::PipelineWorkerRequired);
        }
        if pipeline && carries_audio {
            return Err(MmRefsError::PipelineTakesNoAudio);
        }
    }
    let mut accepted: Option<HashSet<String>> = None;
    for worker in &workers {
        let schemes = worker_media_ref_schemes(*worker);
        if schemes.is_empty() {
            continue;
        }
        accepted = Some(match accepted {
            Some(current) => current.intersection(&schemes).cloned().collect(),
            None => schemes,
        });
    }
    let Some(accepted) = accepted else {
        return Ok(());
    };
    for part in plan.parts() {
        let Some(scheme) = part_scheme(part) else {
            continue;
        };
        if !accepted.contains(&scheme) {
            let mut accepted: Vec<_> = accepted.into_iter().collect();
            accepted.sort();
            return Err(MmRefsError::SchemeNotAccepted {
                scheme,
                accepted: accepted.join(","),
            });
        }
    }
    Ok(())
}

/// The scheme a part's reference is fetched by: a URL part's own, `data`
/// for a base64 source.
fn part_scheme(part: &MediaContentPart) -> Option<String> {
    match part {
        MediaContentPart::ImageUrl { url, .. }
        | MediaContentPart::VideoUrl { url, .. }
        | MediaContentPart::AudioUrl { url, .. } => Some(url_scheme(url)),
        MediaContentPart::ImageBase64 { .. } | MediaContentPart::AudioBase64 { .. } => {
            Some("data".to_string())
        }
        _ => None,
    }
}

/// The data URL a base64 source stands for, built for a wire that takes URLs.
fn data_url(media_type: &str, data: &str) -> String {
    format!("data:{media_type};base64,{data}")
}

/// The wire form of a forwardable part's URL: the text as the request wrote
/// it, or the base64 source a data URL is built from. Classifying a part
/// names the form; only a wire that takes the URL builds it.
enum WireUrl<'a> {
    AsWritten(&'a str),
    Base64 { media_type: &'a str, data: &'a str },
}

impl<'a> WireUrl<'a> {
    /// The URL the wire takes: borrowed as written, or the data URL built
    /// once from the base64 source.
    fn build(&self) -> Cow<'a, str> {
        match self {
            Self::AsWritten(url) => Cow::Borrowed(url),
            Self::Base64 { media_type, data } => Cow::Owned(data_url(media_type, data)),
        }
    }
}

/// Lower-cased URL scheme; `data` for data URLs, empty for bare paths and for
/// a url that begins with whitespace: the reference is forwarded as written and
/// the byte caps read the scheme at offset zero, so nothing reads past it here
/// (the door refuses such a url as an invalid URL).
fn url_scheme(url: &str) -> String {
    url.split_once(':')
        .map(|(scheme, _)| scheme)
        .filter(|scheme| {
            !scheme.is_empty()
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        })
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

/// Classify one part as a forwardable reference: its modality, the wire form
/// of its URL (built only where a wire takes it) and the router's byte cap
/// for inline payloads.
fn forwardable_ref(
    part: &MediaContentPart,
) -> Result<(common::Modality, WireUrl<'_>, usize), MmRefsError> {
    match part {
        MediaContentPart::ImageUrl { url, .. } => Ok((
            common::Modality::Image,
            WireUrl::AsWritten(url.as_str()),
            media::image_max_input_bytes(),
        )),
        MediaContentPart::ImageBase64 {
            media_type, data, ..
        } => Ok((
            common::Modality::Image,
            WireUrl::Base64 { media_type, data },
            media::image_max_input_bytes(),
        )),
        MediaContentPart::VideoUrl { url, .. } => Ok((
            common::Modality::Video,
            WireUrl::AsWritten(url.as_str()),
            media::video_max_input_bytes(),
        )),
        MediaContentPart::ImageData { .. } => {
            Err(MmRefsError::UnsupportedPart("inline image bytes"))
        }
        MediaContentPart::VideoData { .. } => {
            Err(MmRefsError::UnsupportedPart("inline video bytes"))
        }
        MediaContentPart::AudioUrl { url, .. } => Ok((
            common::Modality::Audio,
            WireUrl::AsWritten(url.as_str()),
            media::audio_max_input_bytes(),
        )),
        MediaContentPart::AudioBase64 {
            media_type, data, ..
        } => Ok((
            common::Modality::Audio,
            WireUrl::Base64 { media_type, data },
            media::audio_max_input_bytes(),
        )),
        MediaContentPart::AudioData { .. } => {
            Err(MmRefsError::UnsupportedPart("inline audio bytes"))
        }
        MediaContentPart::ImageEmbeds { .. } => {
            Err(MmRefsError::UnsupportedPart("image embeddings"))
        }
        MediaContentPart::Text { .. } => Err(MmRefsError::UnsupportedPart("text")),
    }
}

/// Canonical wire spelling for an item's `detail` override (`"low"` or
/// `"high"`). `None` and [`ImageDetail::Auto`] carry the default and are
/// omitted from `MediaRef.detail` so workers without `mm_item_detail` can
/// still serve them.
fn wire_detail(detail: Option<ImageDetail>) -> Option<String> {
    match detail {
        Some(ImageDetail::Low) => Some("low".to_string()),
        Some(ImageDetail::High) => Some("high".to_string()),
        None | Some(ImageDetail::Auto) => None,
    }
}

/// The per-item hints `part` carries, as the request sent them: the long-side
/// cap of an image or of each video frame, a video's sampling rate, and an
/// image or video's non-`auto` detail override; none for a kind that takes
/// none. Their bounds are the media pipeline's, applied where it runs (here
/// under router placement, on a worker that applies hints otherwise), so a
/// hint out of range meets one refusal either way.
fn part_hints(part: &MediaContentPart) -> MediaItemHints {
    match part {
        MediaContentPart::ImageUrl {
            detail,
            max_long_side_pixel,
            ..
        }
        | MediaContentPart::ImageBase64 {
            detail,
            max_long_side_pixel,
            ..
        } => MediaItemHints {
            max_long_side_pixel: *max_long_side_pixel,
            fps: None,
            detail: wire_detail(*detail),
        },
        MediaContentPart::VideoUrl {
            detail,
            fps,
            max_long_side_pixel,
            ..
        } => MediaItemHints {
            max_long_side_pixel: *max_long_side_pixel,
            fps: *fps,
            detail: wire_detail(*detail),
        },
        MediaContentPart::Text { .. }
        | MediaContentPart::ImageData { .. }
        | MediaContentPart::ImageEmbeds { .. }
        | MediaContentPart::AudioUrl { .. }
        | MediaContentPart::AudioBase64 { .. }
        | MediaContentPart::AudioData { .. }
        | MediaContentPart::VideoData { .. } => MediaItemHints::default(),
    }
}

/// [`resolve_mm_processing_for`] for a request that is not pinned to SGLang.
#[cfg(test)]
pub(crate) fn resolve_mm_processing(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
    plan: &MediaPlan,
    placeholders: &PlaceholderTokens,
) -> Result<MmProcessing, MmRefsError> {
    let mut plan = plan.clone();
    resolve_mm_processing_for(
        components,
        registry,
        model_id,
        &mut plan,
        placeholders,
        false,
    )
}

/// Whether `part` carries a sizing or sampling hint (`max_long_side_pixel`,
/// `fps`) without allocating.
fn part_has_sizing_hints(part: &MediaContentPart) -> bool {
    match part {
        MediaContentPart::ImageUrl {
            max_long_side_pixel,
            ..
        }
        | MediaContentPart::ImageBase64 {
            max_long_side_pixel,
            ..
        } => max_long_side_pixel.is_some(),
        MediaContentPart::VideoUrl {
            fps,
            max_long_side_pixel,
            ..
        } => fps.is_some() || max_long_side_pixel.is_some(),
        MediaContentPart::Text { .. }
        | MediaContentPart::ImageData { .. }
        | MediaContentPart::ImageEmbeds { .. }
        | MediaContentPart::AudioUrl { .. }
        | MediaContentPart::AudioBase64 { .. }
        | MediaContentPart::AudioData { .. }
        | MediaContentPart::VideoData { .. } => false,
    }
}

/// Whether `part` sets a non-default (`low` or `high`) `detail` override on an
/// image or video part without allocating.
fn part_has_detail(part: &MediaContentPart) -> bool {
    matches!(
        part,
        MediaContentPart::ImageUrl {
            detail: Some(ImageDetail::Low | ImageDetail::High),
            ..
        } | MediaContentPart::ImageBase64 {
            detail: Some(ImageDetail::Low | ImageDetail::High),
            ..
        } | MediaContentPart::VideoUrl {
            detail: Some(ImageDetail::Low | ImageDetail::High),
            ..
        }
    )
}

/// Per-item capability demands present in a forwardable plan, computed without
/// allocating.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PlanHints {
    sizing: bool,
    detail: bool,
}

impl PlanHints {
    /// Whether the plan carries either sizing hints or a non-`auto` `detail`.
    fn any(self) -> bool {
        self.sizing || self.detail
    }
}

/// Whether a part of `plan` carries a non-`auto` `detail` override, which only
/// a worker advertising `mm_item_detail` (or a prepared-input encoder) may
/// take ([`worker_takes_item_detail`]).
pub(crate) fn plan_has_detail(plan: &MediaPlan) -> bool {
    plan.parts().iter().any(part_has_detail)
}

/// Whether a part of `plan` carries a per-item sizing/sampling hint
/// (`max_long_side_pixel`, `fps`), which only a worker advertising
/// `mm_item_hints` may take ([`worker_applies_hints`]).
pub(crate) fn plan_has_hints(plan: &MediaPlan) -> bool {
    plan.parts().iter().any(part_has_sizing_hints)
}

/// Whether this plan is forwardable, and which per-item capabilities it needs:
/// sizing hints (`max_long_side_pixel`, `fps`) and/or non-`auto` `detail`. A
/// part with no reference form at all is the error, whatever its position.
/// Classification only: no part's URL or detail string is allocated here.
fn plan_carries_hints(plan: &MediaPlan) -> Result<PlanHints, MmRefsError> {
    let mut hints = PlanHints::default();
    for part in plan.parts() {
        forwardable_ref(part)?;
        hints.sizing |= part_has_sizing_hints(part);
        hints.detail |= part_has_detail(part);
    }
    Ok(hints)
}

/// The characters of a refused url its refusal echoes, at most: the sentence
/// names the url the client sent, never a whole inline payload.
const URL_ECHO_CHARS: usize = 64;

/// The first `URL_ECHO_CHARS` characters of a refused url, an ellipsis when cut.
fn echoed_url(url: &str) -> String {
    let mut echoed: String = url.chars().take(URL_ECHO_CHARS).collect();
    if url.chars().nth(URL_ECHO_CHARS).is_some() {
        echoed.push_str("...");
    }
    echoed
}

/// The references a forwarded plan carries, read once at the door before any
/// worker is selected, by the rules the router-side pipeline's fetch applies
/// to the same media: a url that is empty or begins with whitespace or a
/// control character (the reference is forwarded as written and the byte caps
/// read the scheme at offset zero; the refusal echoes at most the first
/// `URL_ECHO_CHARS` characters of it), a data URL whose header names no base64
/// payload and an empty payload are refused here in the connector's own
/// words, instead of being forwarded to a worker no engine of which serves
/// them. An inline part's header is read before the door builds its data URL
/// (one `type/subtype` pair of the registration grammar's characters; a
/// payload that does not itself open with a data URL header), since the
/// request names the media type and the wire takes the URL as built. That
/// read is this door's own, with no router-side counterpart: the router
/// placement decodes a base64 source's payload alone and never its media
/// type, so under the automatic placement a malformed header is answered by
/// the placement the request lands on. The symbols and the length of a
/// base64 payload stay the engine's verdict: nothing here reads the payload
/// past the five bytes a data URL header would occupy.
pub(crate) fn check_forwarded_references(plan: &MediaPlan) -> Result<(), MmRefsError> {
    let refused = |index: usize, cause: MediaConnectorError| MmRefsError::InvalidReference {
        index,
        cause: cause.to_string(),
    };
    for (index, part) in plan.parts().iter().enumerate() {
        match part {
            MediaContentPart::ImageUrl { url, .. }
            | MediaContentPart::VideoUrl { url, .. }
            | MediaContentPart::AudioUrl { url, .. } => {
                // The reference is forwarded as written and every byte cap reads
                // the scheme at offset zero: nothing is trimmed here either, so a
                // url that is empty or begins with a control character (DEL and
                // the C1 range among them) or any whitespace is an invalid URL,
                // echoed by a bounded prefix. No scheme begins with one.
                if url.is_empty() || url.starts_with(|c: char| c.is_control() || c.is_whitespace())
                {
                    return Err(refused(
                        index,
                        MediaConnectorError::InvalidUrl(echoed_url(url)),
                    ));
                }
                if opens_a_data_url(url) {
                    data_url_payload(url).map_err(|cause| refused(index, cause))?;
                }
            }
            MediaContentPart::ImageBase64 {
                media_type, data, ..
            }
            | MediaContentPart::AudioBase64 {
                media_type, data, ..
            } => {
                // The wire takes a data URL built here from the part's media
                // type and payload (`data_url`); the header's shape is read
                // before it is built, the payload's symbols are not. The chat
                // door writes `audio/<format>` from `input_audio.format` as
                // sent, so a MIME type or a stray character there is a media
                // type that is not one type/subtype pair; a payload that
                // itself opens with a data URL header (a data URL sent where
                // bare base64 is documented; read trimmed, as the payload rule
                // reads it) would be wrapped a second time. Either is refused
                // as the invalid URL it would make, echoed from the payload's
                // head alone: a refusal copies no payload whole.
                if !media_type_is_a_type_pair(media_type) || opens_a_data_url(data.trim_start()) {
                    let payload_head: String = data.chars().take(URL_ECHO_CHARS).collect();
                    return Err(refused(
                        index,
                        MediaConnectorError::InvalidUrl(echoed_url(&data_url(
                            media_type,
                            &payload_head,
                        ))),
                    ));
                }
                base64_payload(data).map_err(|cause| refused(index, cause))?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Whether `media_type` is one `type/subtype` pair of the media type
/// registration grammar's restricted-name characters (RFC 6838 section 4.2:
/// an alphanumeric first, then alphanumerics and `!#$&-^_.+`), the shape a
/// data URL header carries before its parameters: both halves present,
/// neither holding a second slash, a parameter separator or whitespace.
fn media_type_is_a_type_pair(media_type: &str) -> bool {
    let Some((kind, subtype)) = media_type.split_once('/') else {
        return false;
    };
    let restricted_name = |part: &str| {
        part.starts_with(|c: char| c.is_ascii_alphanumeric())
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "!#$&-^_.+".contains(c))
    };
    restricted_name(kind) && restricted_name(subtype)
}

/// Whether `text` opens with a data URL header (`data:` in any case): a URL
/// part's url that is a data URL, or a base64 payload where the request sent
/// a data URL in place of the bare base64 documented.
fn opens_a_data_url(text: &str) -> bool {
    text.get(..5)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("data:"))
}

/// Build the wire payload from the plan, in authored (prompt) order, each
/// reference with the per-item hints its part carries. A hinted plan goes
/// only to workers that apply hints, where the router's pipeline would have
/// sampled its clips at the rate the request states
/// (`MediaPlan::request_video_fps`) unless a clip states its own: that rate
/// rides each clip without one, so the worker samples it alike. A plan
/// without hints forwards as before.
pub(crate) fn assemble_media_refs(plan: &MediaPlan) -> Result<vllm::MediaRefs, MmRefsError> {
    let request_fps = plan_has_hints(plan)
        .then(|| plan.request_video_fps())
        .flatten();
    let mut items = Vec::with_capacity(plan.parts().len());
    for (index, part) in plan.parts().iter().enumerate() {
        let (modality, url, limit) = forwardable_ref(part)?;
        let url = url.build();
        if let Some(bytes) = data_url_payload_bytes(&url) {
            if bytes > limit {
                return Err(MmRefsError::RefTooLarge {
                    index,
                    bytes,
                    limit,
                });
            }
        }
        let mut item = vllm::MediaRef {
            modality: modality as i32,
            url: url.into_owned(),
            ..Default::default()
        };
        let mut hints = part_hints(part);
        if matches!(part, MediaContentPart::VideoUrl { .. }) {
            hints.fps = hints.fps.or(request_fps);
        }
        item.set_item_hints(hints);
        items.push(item);
    }
    Ok(vllm::MediaRefs { items })
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/refs/tests.rs"]
mod tests;
