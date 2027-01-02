use std::{
    borrow::Cow,
    collections::HashSet,
    fmt::Display,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use axum::response::Response;
use llm_multimodal::{
    hub::HubFetchError, AudioClip, EncoderFieldLayouts, EncoderInputFormat, ImageFrame,
    MediaConnectorError, MediaErrorCode, MediaFault, Modality, MultiModalError, PlaceholderRange,
    PreprocessedEncoderInputs, TransformError, VideoClip,
};
use llm_tokenizer::{Encoding, TokenizerTrait};

use crate::routers::{
    common::retry::mark_non_retryable, error, grpc::proto_wrapper::VLLM_MROPE_GRID_KEYS,
};

pub(crate) struct RegistryTokenizer<'a>(pub(crate) &'a dyn TokenizerTrait);

impl llm_multimodal::Tokenizer for RegistryTokenizer<'_> {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }

    fn encode_text(&self, text: &str) -> Option<Vec<u32>> {
        Some(match self.0.encode(text, false).ok()? {
            Encoding::Hf(inner) => inner.get_ids().to_vec(),
            Encoding::Plain(ids) | Encoding::Tiktoken(ids) => ids,
        })
    }
}

mod assemble;
mod capability;
mod config;
mod detect;
pub(crate) mod ec_push;
mod encoder_budget;
mod inflight;
mod item_limits;
mod pixel_cache;
mod plan;
mod prefill_prefix;
mod process;
mod refs;
mod resolve;
mod serialize;
mod settings;
mod transparency;
mod transport;
pub mod worker;

#[cfg(test)]
pub(crate) use assemble::tests::single_image_intermediate;
pub(crate) use assemble::{
    assemble_multimodal_data, assemble_multimodal_data_after_encode,
    assemble_tokenspeed_for_encode, encode_routing_hashes, worker_accepts_intermediate,
};
pub(crate) use capability::{
    decode_takes_media_identity, ensure_backend_supports_modalities, ensure_model_accepts_media,
    fleet_reads_format, media_counts, prefill_returns_media_identity, request_needs_vision,
    worker_language_model_only, worker_takes_stripped_refs_side, MediaFacts,
};
#[cfg(test)]
pub(crate) use config::tests::{hub_answering, HubEnv};
pub(crate) use config::{
    load_image_preprocessor_config, load_video_preprocessor_config, multimodal_config_from_tekken,
    MultimodalComponents, MultimodalConfigRegistry, MultimodalModelConfig,
};
pub(crate) use detect::{media_plan_chat, media_plan_chat_as_rendered, media_plan_messages};
pub(crate) use encoder_budget::engine_encoder_budget;
pub(crate) use inflight::{
    reserve_multimodal_inflight, InflightPermit, UNIT_BYTES as INFLIGHT_UNIT_BYTES,
};
pub(crate) use item_limits::engine_item_limits;
pub(crate) use plan::{
    anchor_rendered_markers, prepare_placeholder_tokens, resolve_media_part_order,
    validate_rendered_media_anchors, DeploymentFault, MediaPlan, PlaceholderTokens, RequestRefusal,
};
pub(crate) use prefill_prefix::prefill_image_prefix;
pub(crate) use process::process_multimodal_plan;
pub(crate) use refs::{
    assemble_media_refs, check_forwarded_references, ensure_selection_supports_media_refs,
    media_refs_pipeline_pin, models_without_media_processing, pipeline_admits, plan_has_detail,
    plan_has_hints, plan_has_low_detail, pool_processes_media_refs,
    registration_lacks_media_processing, resolve_mm_processing_for, worker_accepts_media_refs,
    worker_applies_hints, worker_supports_ec_transfer, worker_takes_item_detail, MmProcessing,
    MmRefsError, GATEWAY_PIPELINE_PROCESSOR,
};
#[cfg(test)]
pub(crate) use refs::{MM_ITEM_DETAIL_LABEL, MM_ITEM_HINTS_LABEL, MM_PROCESSOR_LABEL};
pub(crate) use resolve::{resolve_media, MediaContext, ResolvedMedia};
pub(crate) use serialize::WireMismatch;
pub(crate) use settings::{init_mm_settings, mm_settings, MultimodalSettings};
pub(crate) use transport::{
    init_mm_transport_defaults, mm_image_wire_facts_over, mm_rdma_exporter,
};

/// A typed [`WireMismatch`] (the model's workers changed between preparation and selection) is the
/// gateway's transient state, answered with a retryable status.
pub(crate) fn assembly_error_response(error: &anyhow::Error) -> Response {
    if WireMismatch::is(error) {
        error::service_unavailable("multimodal_wire_changed", format!("{error}"))
    } else {
        error::bad_request("multimodal_not_supported", format!("{error}"))
    }
}

pub(crate) fn processing_failed_message(error: &anyhow::Error) -> String {
    let cause = if let Some(media) = media_verdict(error) {
        media.to_string()
    } else if let Some(tracker) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<MultiModalError>())
    {
        tracker.to_string()
    } else {
        format!("{error:#}")
    };
    format!("Multimodal processing failed: {cause}")
}

pub(crate) fn media_verdict(error: &anyhow::Error) -> Option<&MediaConnectorError> {
    error.chain().find_map(|cause| {
        if let Some(media) = cause.downcast_ref::<MediaConnectorError>() {
            return Some(media);
        }
        match cause.downcast_ref::<MultiModalError>() {
            Some(MultiModalError::Media(media)) => Some(media),
            _ => None,
        }
    })
}

pub(crate) fn processing_failed_response(error: &anyhow::Error) -> Response {
    let message = processing_failed_message(error);
    if encoder_budget::ItemOverEncoderBudget::is(error) {
        return error::bad_request(encoder_budget::ITEM_OVER_ENCODER_BUDGET_CODE, message);
    }
    if process::VideoDecoderUnavailable::is(error) {
        return invalid_multimodal_request(format!("{error:#}"));
    }
    if process::ImageSizeRefused::is(error) {
        return error::bad_request(MediaErrorCode::InvalidRequest.as_str(), message);
    }
    if let Some(response) = config_unavailable_response(error) {
        return response;
    }
    if let Some(media) = media_verdict(error) {
        return match media.fault() {
            MediaFault::Client => error::bad_request(media.code().as_str(), message),
            MediaFault::Transient => {
                let mut response = error::bad_gateway(media.code().as_str(), message);
                mark_non_retryable(&mut response);
                response
            }
            MediaFault::Internal => error::internal_error(PIPELINE_CODE, message),
        };
    }
    let ours = error.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<MultiModalError>(),
            Some(MultiModalError::Join(_))
        ) || matches!(
            cause.downcast_ref::<TransformError>(),
            Some(TransformError::ReserveRefused(_))
        ) || cause.downcast_ref::<tokio::task::JoinError>().is_some()
    });
    if ours {
        error::internal_error(PIPELINE_CODE, message)
    } else {
        error::bad_request(PIPELINE_CODE, message)
    }
}

pub(crate) fn is_request_media_fault(error: &anyhow::Error) -> bool {
    encoder_budget::ItemOverEncoderBudget::is(error)
        || process::VideoDecoderUnavailable::is(error)
        || process::ImageSizeRefused::is(error)
        || (!HubFetchError::is(error)
            && media_verdict(error).is_some_and(|media| media.fault() == MediaFault::Client))
}

/// What a log may show of the failure above DEBUG. A media error's text may name the media's URL or
/// quote a decoder's panic, so its kind alone shows, and no panic's message does.
pub(crate) fn loggable_failure(error: &anyhow::Error) -> Option<String> {
    let Some(media) = media_verdict(error) else {
        let panicked = error.chain().any(|cause| {
            cause
                .downcast_ref::<tokio::task::JoinError>()
                .is_some_and(tokio::task::JoinError::is_panic)
        });
        return Some(if panicked {
            "a task panicked".to_string()
        } else {
            format!("{error:#}")
        });
    };
    match media {
        MediaConnectorError::Blocking(_) => Some("the media decode task failed".to_string()),
        MediaConnectorError::DecodeIo(io) => {
            Some(format!("I/O error while decoding media: {:?}", io.kind()))
        }
        MediaConnectorError::DecoderUnavailable(io) => {
            Some(format!("media decoder unavailable: {:?}", io.kind()))
        }
        MediaConnectorError::InputBudgetExhausted(_) => {
            Some("the input budget is exhausted".to_string())
        }
        _ => None,
    }
}

/// Left retryable: nothing of the model is kept from the failed attempt, so the next request
/// resolves the checkpoint again.
pub(crate) fn config_unavailable_response(error: &anyhow::Error) -> Option<Response> {
    HubFetchError::is(error).then(|| {
        error::bad_gateway(
            "multimodal_config_unavailable",
            "The model's configuration could not be fetched from the model hub; \
             retry the request",
        )
    })
}

const PIPELINE_CODE: &str = "multimodal_processing_failed";

pub(crate) fn preparation_fault_response() -> Response {
    error::internal_error(
        PIPELINE_CODE,
        "The gateway could not prepare media processing for this model; \
         the request is not at fault",
    )
}

pub(crate) fn invalid_multimodal_request(error: impl Display) -> Response {
    error::bad_request(
        MediaErrorCode::InvalidRequest.as_str(),
        format!("Invalid multimodal request: {error}"),
    )
}

pub(crate) fn log_mm_timing_enabled() -> bool {
    mm_settings().log_mm_timing.value
}

/// Period of the media buffer pool trim: the pool frees an idle buffer at the second tick after
/// its return, so 30 to 60 seconds after the last image request used it.
const POOL_TRIM_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

#[expect(
    clippy::disallowed_methods,
    reason = "a tick for the life of the process; nothing waits for it at shutdown"
)]
pub(crate) fn spawn_buffer_pool_trim() {
    tokio::spawn(trim_on_a_period(
        &POOL_TRIMMER,
        llm_multimodal::buffer_pool::trim_if_quiet,
    ));
}

static POOL_TRIMMER: AtomicBool = AtomicBool::new(false);

struct TrimRole(&'static AtomicBool);

impl TrimRole {
    fn claim(held: &'static AtomicBool) -> Option<Self> {
        // The guard is made only where the exchange won: one made on a lost
        // exchange would give the role back at its drop.
        held.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self(held))
    }
}

impl Drop for TrimRole {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A process may start several routers and the pool reads two calls in a row as a period apart
/// whoever makes them, so one task trims at a time.
async fn trim_on_a_period(held: &'static AtomicBool, trim: impl Fn() -> usize) {
    let mut tick = tokio::time::interval(POOL_TRIM_EVERY);
    // A late tick is not caught up: ticks stay a period apart, so a trim frees a buffer only
    // after a whole period in which no take needed it.
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut role = None;
    loop {
        tick.tick().await;
        if role.is_none() {
            // Taken at one tick and used from the next: the holder before
            // this one may have trimmed less than a period ago.
            role = TrimRole::claim(held);
            continue;
        }
        let freed = trim();
        if freed > 0 {
            tracing::debug!(freed, "the media buffer pool freed its idle buffers");
        }
    }
}

pub(crate) struct MultimodalOutput {
    pub expanded_token_ids: Vec<u32>,
    pub intermediate: MultimodalIntermediate,
}

#[derive(Debug)]
pub(crate) struct MultimodalIntermediate {
    batches: Vec<PrecomputedMultimodalIntermediate>,
    encoder_input_format: EncoderInputFormat,
    image_prompt_tokens: Option<u32>,
    /// `true` until the spec says otherwise.
    language_model_reads_grids: bool,
    mm_hash_salt: Option<Cow<'static, str>>,
}

impl MultimodalIntermediate {
    pub(crate) fn try_new(batches: Vec<PrecomputedMultimodalIntermediate>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !batches.is_empty(),
            "multimodal intermediate requires at least one batch"
        );
        let mut modalities = HashSet::with_capacity(batches.len());
        for batch in &batches {
            let modality = batch.media.modality();
            anyhow::ensure!(
                modalities.insert(modality),
                "multimodal intermediate contains duplicate {modality} batches"
            );
            anyhow::ensure!(
                batch.media.len() > 0,
                "multimodal intermediate contains an empty {modality} batch"
            );
        }
        Ok(Self {
            batches,
            encoder_input_format: EncoderInputFormat::Reference,
            image_prompt_tokens: None,
            language_model_reads_grids: true,
            mm_hash_salt: None,
        })
    }

    pub(crate) fn with_encoder_input_format(mut self, format: EncoderInputFormat) -> Self {
        self.encoder_input_format = format;
        self
    }

    pub(crate) fn encoder_input_format(&self) -> EncoderInputFormat {
        self.encoder_input_format
    }

    pub(crate) fn with_image_prompt_tokens(mut self, image_prompt_tokens: Option<u32>) -> Self {
        self.image_prompt_tokens = image_prompt_tokens;
        self
    }

    pub(crate) fn image_prompt_tokens(&self) -> Option<u32> {
        self.image_prompt_tokens
    }

    pub(crate) fn batches(&self) -> &[PrecomputedMultimodalIntermediate] {
        &self.batches
    }

    pub(crate) fn with_language_model_reads_grids(
        mut self,
        language_model_reads_grids: bool,
    ) -> Self {
        self.language_model_reads_grids = language_model_reads_grids;
        self
    }

    pub(crate) fn language_model_reads_grids(&self) -> bool {
        self.language_model_reads_grids
    }

    /// A decode side that needs grids cannot be served by a decode worker without a vision encoder.
    pub(crate) fn decode_side_needs_grids(&self) -> bool {
        self.language_model_reads_grids && self.has_grids()
    }

    fn has_grids(&self) -> bool {
        self.batches.iter().any(|batch| {
            batch
                .preprocessed
                .model_specific
                .keys()
                .any(|key| VLLM_MROPE_GRID_KEYS.contains(&key.as_str()))
        })
    }

    pub(crate) fn set_mm_hash_salt(&mut self, salt: impl Into<Cow<'static, str>>) {
        self.mm_hash_salt = Some(salt.into());
    }

    #[cfg(test)]
    pub(crate) fn mm_hash_salt(&self) -> Option<&str> {
        self.mm_hash_salt.as_deref()
    }

    pub(crate) fn take_mm_hash_salt(&mut self) -> Option<Cow<'static, str>> {
        self.mm_hash_salt.take()
    }

    pub(crate) fn into_batches(self) -> Vec<PrecomputedMultimodalIntermediate> {
        self.batches
    }
}

#[derive(Debug, Clone)]
pub(crate) enum MediaBatch {
    Images(Vec<Arc<ImageFrame>>),
    Audios(Vec<Arc<AudioClip>>),
    Videos(Vec<Arc<VideoClip>>),
}

impl MediaBatch {
    pub(crate) fn modality(&self) -> Modality {
        match self {
            Self::Images(_) => Modality::Image,
            Self::Audios(_) => Modality::Audio,
            Self::Videos(_) => Modality::Video,
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Images(items) => items.len(),
            Self::Audios(items) => items.len(),
            Self::Videos(items) => items.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PromptBinding {
    pub item_index: usize,
    pub prompt_ordinal: usize,
    pub structural: PlaceholderRange,
    pub patches: Vec<PlaceholderRange>,
}

#[derive(Debug)]
pub(crate) struct PrecomputedMultimodalIntermediate {
    pub preprocessed: PreprocessedEncoderInputs,
    pub media: MediaBatch,
    pub bindings: Vec<PromptBinding>,
    pub placeholder_token_id: Option<u32>,
    pub field_layouts: EncoderFieldLayouts,
    pub keep_on_cpu_keys: Vec<String>,
    /// Wire key of the primary encoder tensor when the model's forward does not take
    /// `pixel_values` (DeepSeek-V4.1 takes `patches`); `None` keeps the default name.
    pub encoder_input_key: Option<String>,
    /// Per-video temporal-group timestamps in seconds for families that carry explicit video
    /// timestamps to the encoder/prefill pipeline; `None` for images and non-timestamped families.
    pub video_timestamps: Option<Vec<Option<Vec<f64>>>>,
}

pub(crate) fn record_decoder_availability() -> (bool, bool) {
    use crate::observability::metrics::Metrics;
    let available = llm_multimodal::jpeg_turbo::turbojpeg_available();
    Metrics::set_mm_turbojpeg_available(available);
    let webp = llm_multimodal::webp_native::webp_available();
    Metrics::set_mm_webp_available(webp);
    (available, webp)
}

/// Without libjpeg-turbo the pure-Rust decoder's pixels differ from PIL's by a few levels, an
/// embedding shift against an engine that decodes with PIL.
pub(crate) fn report_jpeg_decoder() {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    // Gauges on every call, log lines once: a caller building components before start-up installs
    // its recorder would consume the once block on the no-op recorder.
    let (available, _webp) = record_decoder_availability();
    ONCE.get_or_init(|| {
        if available {
            tracing::info!("JPEG decode uses libjpeg-turbo with PIL's defaults");
        } else {
            tracing::warn!(
                "libturbojpeg not found: JPEGs decode with the pure-Rust decoder, whose pixels \
                 differ from PIL's by a few levels; install libjpeg-turbo for exact parity with \
                 an engine that decodes with PIL, or start with `--mm-turbojpeg require` to \
                 refuse to serve without it"
            );
        }
        match llm_multimodal::webp_native::webp_version() {
            Some(version) => tracing::info!(%version, "WebP decode uses libwebp"),
            None => tracing::info!(
                "libwebp not found: WebP files decode with the pure-Rust decoder (the same \
                 pixels, several times the cost); install libwebp for the faster decode"
            ),
        }
        match llm_multimodal::missing_video_decoder() {
            None => tracing::info!("video decode has its decoder"),
            Some(why) => tracing::warn!(
                "video input cannot be decoded by this process: {why}; a request with a video \
                 part is refused up front until it can"
            ),
        }
    });
}

/// Start-up calls it in every routing mode before anything binds; later builds call it again.
pub(crate) fn enforce_jpeg_decoder_policy(
    policy: llm_multimodal::jpeg_turbo::TurboJpegPolicy,
) -> anyhow::Result<()> {
    static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    llm_multimodal::jpeg_turbo::enforce_policy(policy).map_err(|error| {
        anyhow::anyhow!("{error} (the gauge smg_mm_turbojpeg_available reads 0 for this process)")
    })?;
    if policy == llm_multimodal::jpeg_turbo::TurboJpegPolicy::Require {
        SAID.get_or_init(|| {
            tracing::info!("libjpeg-turbo is required by the TurboJPEG policy and was loaded");
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/tests.rs"]
mod tests;
