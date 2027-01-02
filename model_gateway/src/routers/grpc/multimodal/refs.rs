//! Decides per request whether the router preprocesses media itself or forwards references to a
//! gRPC worker that processes them, and builds the wire payload.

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
pub(crate) use smg_worker::labels::{
    worker_applies_detail, worker_applies_hints, worker_takes_item_detail,
    GATEWAY_PIPELINE_PROCESSOR, MM_ITEM_DETAIL_LABEL, MM_ITEM_HINTS_LABEL,
};
#[cfg(test)]
pub(crate) use smg_worker::labels::{MM_MEDIA_REF_SCHEMES_LABEL, MM_PROCESSOR_LABEL};
use smg_worker::{
    identity::basic::{RuntimeType, Worker, WorkerType},
    labels::{self, MediaRefSchemes, SUPPORTS_VISION_LABEL},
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MmProcessing {
    Router,
    Worker,
}

impl MmProcessing {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Router => "router",
            Self::Worker => "worker",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MmRefsError {
    /// Neither side can apply a part's per-item hints (long-side cap, sampling rate): not every
    /// worker of the model does, or none that does may take the plan's media; and the router has no
    /// spec for the model, or only the worker processes the modality (audio).
    HintUnsupported,
    /// The plan forwards per-item hints and no candidate selection had applies them, or the one
    /// picked does not: that worker would serve the media unsized.
    HintsNotAppliedBySelection,
    /// The plan forwards per-item `detail` and no candidate selection had applies it, or the one
    /// picked does not: a worker without `mm_item_detail` would ignore or refuse the override.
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
    /// A reference the request got wrong, refused before any worker is selected, in the media
    /// connector's words (`cause`), by `check_forwarded_references`.
    InvalidReference { index: usize, cause: String },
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
    /// The model has registered workers and none processes media references, under `--mm-processing
    /// worker`.
    NoCapableWorker { model: String, workers: usize },
}

impl MmRefsError {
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

pub(crate) fn worker_accepts_media_refs(worker: &dyn Worker) -> bool {
    labels::accepts_media_refs(worker)
}

pub(crate) fn worker_supports_ec_transfer(worker: &dyn Worker) -> bool {
    worker
        .metadata()
        .spec
        .labels
        .get("supports_ec_transfer")
        .is_some_and(|value| value == "true")
}

pub(crate) fn worker_runs_gateway_pipeline(worker: &dyn Worker) -> bool {
    labels::runs_gateway_pipeline(worker)
}

fn plan_needs_gateway_pipeline(plan: &MediaPlan, placeholders: &PlaceholderTokens) -> bool {
    !placeholders.is_worker_only()
        && plan
            .modalities()
            .iter()
            .any(|&modality| !placeholders.worker_expandable(modality))
}

/// On an EPD router with encode workers, only those take references; prefill and decode consume the
/// encoder's identity, not the raw references.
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

fn fleet_runs_gateway_pipeline(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
) -> bool {
    let workers = registry.get_canonical_by_model(model_id);
    let mut capable = ref_target_workers(components, &workers)
        .filter(|worker| worker_accepts_media_refs(worker.as_ref()))
        .peekable();
    capable.peek().is_some() && capable.all(|worker| worker_runs_gateway_pipeline(worker.as_ref()))
}

pub(crate) fn pipeline_admits(pin: PipelinePin, worker: &dyn Worker) -> bool {
    match pin {
        PipelinePin::Any => true,
        PipelinePin::Only => worker_runs_gateway_pipeline(worker),
        PipelinePin::Never => !worker_runs_gateway_pipeline(worker),
    }
}

/// Counts every registered worker, healthy or not, so a health flap never flips a model between
/// placements.
fn fleet_applies_media_hints(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
    pin: PipelinePin,
    needs_hints: bool,
    needs_detail: bool,
) -> bool {
    let workers = registry.get_canonical_by_model(model_id);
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

fn encoder_takes_ref_handoff(worker: &dyn Worker) -> bool {
    match PdProtocol::encode_handoff(worker.metadata().spec.runtime_type) {
        Some(EncodeHandoff::PreparedInput) => true,
        Some(EncodeHandoff::Push) => worker_supports_ec_transfer(worker),
        Some(EncodeHandoff::Rendezvous) | None => false,
    }
}

fn fleet_has_any_detail_worker(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
    pin: PipelinePin,
) -> bool {
    let workers = registry.get_canonical_by_model(model_id);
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
            let snapshot = registry.get_canonical_routing_snapshot(model_id);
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
            let snapshot = registry.get_canonical_routing_snapshot(model_id);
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

fn pool_has_encode_worker<'a>(workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>) -> bool {
    workers
        .into_iter()
        .any(|worker| matches!(worker.worker_type(), WorkerType::Encode))
}

pub(crate) fn pool_processes_media_refs<'a>(
    pool: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
) -> bool {
    pool.into_iter()
        .any(|worker| worker_accepts_media_refs(worker.as_ref()))
}

pub(crate) fn registration_lacks_media_processing<'a>(
    worker: &dyn Worker,
    pool: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
) -> bool {
    vision_worker_without_media_processing(worker) && !pool_has_encode_worker(pool)
}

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

fn ensure_worker_expandable(
    plan: &MediaPlan,
    placeholders: &PlaceholderTokens,
    pipeline_fleet: bool,
) -> Result<(), MmRefsError> {
    for &modality in plan.modalities() {
        // Audio uses the native worker processor; preprocessed audio tensors are unsupported on
        // vLLM's router-processing path.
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

/// Checked before the hint fallback, so a request the pipeline would refuse at selection keeps the
/// cheap refusal instead of a fetch and a decode first.
fn router_serves(plan: &MediaPlan, placeholders: &PlaceholderTokens) -> bool {
    !placeholders.is_worker_only()
        && plan
            .modalities()
            .iter()
            .all(|&modality| runtime_supports_modality(RuntimeType::Vllm, modality))
}

fn ensure_fleet_processes_media_refs(
    registry: &WorkerRegistry,
    model_id: &str,
) -> Result<(), MmRefsError> {
    let workers = registry.get_canonical_by_model(model_id);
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

pub(crate) fn resolve_mm_processing_for(
    components: &MultimodalComponents,
    registry: &WorkerRegistry,
    model_id: &str,
    plan: &mut MediaPlan,
    placeholders: &PlaceholderTokens,
    pins_sglang: bool,
) -> Result<MmProcessing, MmRefsError> {
    let mut drop_detail = false;
    // `detail` stays on the wire only for families whose spec resizes source media by it (e.g.
    // MiniMax-M3) and worker-only models; other known-spec families ignore it on both pipelines.
    let detail_relevant = placeholders.resizes_source_images() || placeholders.is_worker_only();
    // Preprocess `detail="low"` on the router for low-detail-capped specs (e.g. DeepSeek-V4.1) so
    // pre-upgrade `mm_item_detail` workers never serve full resolution and no fleet scan is added.
    let low_detail_fallback = components.processing != MmProcessingMode::Router
        && placeholders.resizes_low_detail_images()
        && plan_has_low_detail(plan)
        && router_serves(plan, placeholders);
    let (resolved, reason) = match components.processing {
        MmProcessingMode::Router => (MmProcessing::Router, "config"),
        MmProcessingMode::Worker => {
            let mut hints = plan_carries_hints(plan)?;
            hints.detail &= detail_relevant;
            let hinted = hints.any();
            let pin = media_refs_pipeline_pin(plan, placeholders);
            if low_detail_fallback {
                (MmProcessing::Router, "detail_fallback")
            } else if hinted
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
            if !plan.is_forwardable() {
                (MmProcessing::Router, "plan_not_forwardable")
            } else if low_detail_fallback {
                (MmProcessing::Router, "detail_fallback")
            } else {
                let needs_detail = detail_relevant && plan_has_detail(plan);
                // Every registered worker, healthy or not: a health flap must
                // not flip a model between modes request to request.
                let workers = registry.get_canonical_by_model(model_id);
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
            }
        }
    };

    // Intentional fallback: many OpenAI SDK callers send `detail: "high"` by default and vLLM's
    // `inprocess`/`redis` processors ignore it, so a 400 would break existing traffic.
    if drop_detail {
        tracing::debug!(
            model = model_id,
            "Dropping per-item media detail because neither the router nor the worker fleet can apply it"
        );
        plan.clear_detail();
    } else if resolved == MmProcessing::Worker && !detail_relevant && plan_has_detail(plan) {
        // Known-spec families with `!resizes_source_images()` ignore `detail`: omit it so
        // `inprocess`/`redis`/older workers never refuse the reference.
        plan.clear_detail();
    }

    if resolved == MmProcessing::Worker {
        check_forwarded_references(plan)?;
    }

    if resolved == MmProcessing::Router && placeholders.is_worker_only() {
        return Err(MmRefsError::RouterSpecMissing);
    }

    Metrics::record_mm_processing(
        registry.metric_model_label(model_id),
        resolved.as_str(),
        reason,
    );
    Ok(resolved)
}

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
    let stated = workers.iter().map(|w| &w.metadata().media_ref_schemes);
    if stated.clone().all(MediaRefSchemes::refuses_none) {
        return Ok(());
    }
    let taken = |scheme: &str| stated.clone().all(|stated| stated.takes(scheme));
    // A scheme is asked for once, and only a taken one is kept: a request can send more schemes than
    // the workers state, and an encoder stands in the list once for each of its images.
    let mut passed: Vec<String> = Vec::new();
    let mut schemes = plan.parts().iter().filter_map(part_scheme);
    let refused = loop {
        match schemes.next() {
            None => return Ok(()),
            Some(scheme) if passed.contains(&scheme) => {}
            Some(scheme) if taken(&scheme) => passed.push(scheme),
            Some(scheme) => break scheme,
        }
    };
    let mut accepted: BTreeSet<_> = stated.clone().flat_map(MediaRefSchemes::stated).collect();
    accepted.retain(|scheme| taken(scheme));
    let accepted = Vec::from_iter(accepted).join(",");
    Err(MmRefsError::SchemeNotAccepted {
        scheme: refused,
        accepted,
    })
}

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

fn data_url(media_type: &str, data: &str) -> String {
    format!("data:{media_type};base64,{data}")
}

enum WireUrl<'a> {
    AsWritten(&'a str),
    Base64 { media_type: &'a str, data: &'a str },
}

impl<'a> WireUrl<'a> {
    fn build(&self) -> Cow<'a, str> {
        match self {
            Self::AsWritten(url) => Cow::Borrowed(url),
            Self::Base64 { media_type, data } => Cow::Owned(data_url(media_type, data)),
        }
    }
}

/// Empty for bare paths and for a url that begins with whitespace; `data` for data URLs.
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

/// `None` and [`ImageDetail::Auto`] are omitted from `MediaRef.detail`, so workers without
/// `mm_item_detail` can still serve them.
fn wire_detail(detail: Option<ImageDetail>) -> Option<String> {
    match detail {
        Some(ImageDetail::Low) => Some("low".to_string()),
        Some(ImageDetail::High) => Some("high".to_string()),
        None | Some(ImageDetail::Auto) => None,
    }
}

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PlanHints {
    sizing: bool,
    detail: bool,
}

impl PlanHints {
    fn any(self) -> bool {
        self.sizing || self.detail
    }
}

fn part_has_low_detail(part: &MediaContentPart) -> bool {
    matches!(
        part,
        MediaContentPart::ImageUrl {
            detail: Some(ImageDetail::Low),
            ..
        } | MediaContentPart::ImageBase64 {
            detail: Some(ImageDetail::Low),
            ..
        }
    )
}

pub(crate) fn plan_has_low_detail(plan: &MediaPlan) -> bool {
    plan.parts().iter().any(part_has_low_detail)
}

pub(crate) fn plan_has_detail(plan: &MediaPlan) -> bool {
    plan.parts().iter().any(part_has_detail)
}

pub(crate) fn plan_has_hints(plan: &MediaPlan) -> bool {
    plan.parts().iter().any(part_has_sizing_hints)
}

fn plan_carries_hints(plan: &MediaPlan) -> Result<PlanHints, MmRefsError> {
    let mut hints = PlanHints::default();
    for part in plan.parts() {
        forwardable_ref(part)?;
        hints.sizing |= part_has_sizing_hints(part);
        hints.detail |= part_has_detail(part);
    }
    Ok(hints)
}

/// At most this many characters of a refused url are echoed: never a whole inline payload.
const URL_ECHO_CHARS: usize = 64;

fn echoed_url(url: &str) -> String {
    let mut echoed: String = url.chars().take(URL_ECHO_CHARS).collect();
    if url.chars().nth(URL_ECHO_CHARS).is_some() {
        echoed.push_str("...");
    }
    echoed
}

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
                // The chat door writes `audio/<format>` from `input_audio.format` as sent, so the
                // header may not be one type/subtype pair; refusals echo the payload's head alone.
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

/// RFC 6838 section 4.2 restricted names: an alphanumeric first, then alphanumerics and
/// `!#$&-^_.+`.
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

fn opens_a_data_url(text: &str) -> bool {
    text.get(..5)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("data:"))
}

/// The request-level video rate rides each clip without its own, so a hint-applying worker samples
/// as the router would; a plan without hints gets no request-level rate.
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
