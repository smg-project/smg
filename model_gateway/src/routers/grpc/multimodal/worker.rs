//! The Router's media pipeline run worker-side. A Rust gRPC servicer that
//! processes media references itself fetches, decodes,
//! preprocesses and expands the placeholders with the code the Router runs
//! for `--mm-processing router`, so the engine receives what the Router
//! would have sent, without the Router carrying the pixels.
//!
//! Only the pipeline is here; the Router's own concerns (worker selection,
//! shared-memory transport, metrics) stay with the Router. The servicer's
//! lifecycle owner implements its `MediaProcessor` over [`WorkerMediaPipeline`].

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use anyhow::Context;
use llm_multimodal::{
    configure_parallelism,
    data_url::data_url_payload_bytes,
    jpeg_turbo::TurboJpegPolicy,
    registry::modality_limit_override,
    vision::{
        processor::{VideoBuffer, VideoMemoryReservation},
        PreProcessorConfig,
    },
    EncoderDtype, FrameSampling, ImageDetail, MediaConnector, MediaConnectorConfig,
    MediaConnectorError, MediaContentPart, MediaErrorCode, MediaFault, MediaFetchRetryConfig,
    Modality, ModelMetadata, ModelRegistry, MultiModalError, Parallelism, TransformError,
    POOL_THREADS_ENV,
};
use llm_tokenizer::TokenizerTrait;
use openai_protocol::worker::MmProcessingMode;
use smg_grpc_client::{
    sglang_proto as sglang, vllm_proto as vllm, MediaItemHints, WorkerMediaFault,
};
use smg_worker::{
    connection::http_client::build_with,
    identity::basic::{RuntimeType, WorkerType},
};
use tracing::{info, warn};

use super::{
    assemble::{
        assemble_sglang_batches, assemble_sglang_compact_batches, assemble_vllm_batches_with,
        CompactItemOptions, FloatsForDeviceNormalization, SglangCompactOutput, VllmAssembly,
    },
    capability::runtime_reads_format,
    config::{
        MultimodalComponents, MultimodalConfigRegistry, MultimodalModelConfig, VisionProcessors,
    },
    encoder_budget::{check_image_size_feature_budget, ItemOverEncoderBudget},
    media_verdict, mm_settings,
    pixel_cache::pixel_cache_with_budget,
    plan::{prepare_placeholder_tokens, validate_rendered_media_anchors, MediaPlan},
    process::{on_pool_unrecorded, process_multimodal_plan_with_admission, PreprocessAdmission},
    MediaBatch, RegistryTokenizer,
};
use crate::routers::grpc::proto_wrapper::vllm_mm_identity;

/// A worker serves one model: the config registry's one key.
const CONFIG_KEY: &str = "worker";

/// The URL schemes the pipeline fetches: what the Router forwards by reference.
pub const SCHEMES: &str = "http,https,data";

/// How pixels are written for the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Rescaled and normalized here, written in the engine's dtype: for an
    /// engine that applies no normalization of its own.
    Normalized,
    /// The image's own `0..=255` bytes (`uint8`): for an engine that rescales
    /// and normalizes on device (vLLM's `mm_device_do_normalize`), which
    /// would otherwise normalize twice.
    RawU8,
}

/// What a worker's pipeline is built from.
#[derive(Debug, Clone)]
pub struct WorkerMediaSettings {
    /// Directory (or Hub id) holding the model's `config.json` and
    /// preprocessor configs.
    pub model_dir: String,
    /// Resolved tokenizer directory; defaults to the model directory.
    pub tokenizer_dir: Option<String>,
    /// The id the model specs match on: the served model path or Hub id.
    pub model_id: String,
    /// The name the model is served under, for messages an operator reads;
    /// `model_id` is often a loader's cache directory.
    pub served_model_name: Option<String>,
    pub pixel_format: PixelFormat,
    /// The engine's dtype (`bfloat16`, `float16`, `float32`); normalized
    /// pixels are written in it directly, so nothing downstream casts them.
    pub encoder_dtype: String,
    /// The engine's `mm_processor_kwargs`, laid over the preprocessor
    /// configs as its own processor would take them. A key the config has
    /// no field for is refused at construction.
    pub processor_kwargs: serde_json::Map<String, serde_json::Value>,
    /// Media items a request may carry per modality; `None` keeps the model
    /// spec's limits.
    pub max_items: Option<usize>,
    /// The engine's own per-prompt media limits (vLLM's
    /// `--limit-mm-per-prompt`) by modality: the ceiling the pipeline's own
    /// limits tighten but never loosen. Empty when they are not known.
    pub engine_item_limits: HashMap<Modality, usize>,
    /// Cap on an inline (`data:`) item's decoded size; fetched items are
    /// capped by the connector's own limits.
    pub max_item_bytes: Option<usize>,
    pub allowed_domains: Option<Vec<String>>,
    /// Per-attempt budget for an image or audio fetch by URL, connect to last byte.
    pub fetch_timeout: Duration,
    /// Per-attempt budget for a video fetch by URL, connect to last byte.
    pub video_fetch_timeout: Duration,
    /// Retry policy for transient HTTP media URL fetch failures (disabled by default).
    pub fetch_retry: MediaFetchRetryConfig,
    /// The engine's own video frame budget: its `--media-io-kwargs`
    /// `video.num_frames` when set (`0` for every frame), else its loader's
    /// default; `None` when unknown. A spec that samples the way the engine's
    /// loader does takes it in place of its own constant.
    pub video_frame_budget: Option<usize>,
    /// The engine's loader rules as the launcher reported them
    /// (`--media-io-kwargs video.fps=2`, `VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic`,
    /// several joined by `; `); `None` when it reported none. Refused at
    /// construction for the entries that reach the family as
    /// `loader_rule_conflict` classifies them (every rule the default loader
    /// reads for a family on that loader, the flag rules for a family whose
    /// loader the engine registers for its processor class, none for a
    /// sampler that never followed a loader): a spec that samples the way a
    /// loader does would otherwise sample a clip differently from the engine's
    /// own server. The interval walk is refused none and takes the rate a
    /// `video.fps` entry states (`interval_walk_start_fps`).
    pub video_loader_rule: Option<String>,
    /// The engine's encoder budget: the most feature tokens it can place for
    /// one media item (vLLM's encoder-cache budget, the "budget of N tokens"
    /// of its start-up line); `None` when the launcher could not tell. An
    /// item above it is refused before it reaches the engine, which would
    /// never schedule it (see `super::encoder_budget`).
    pub encoder_budget: Option<usize>,
    /// What the pipeline does when libjpeg-turbo cannot be loaded, as the
    /// launcher resolved it: `Require` refuses to construct the pipeline, so
    /// the servicer does not start, rather than serve the fallback decoder's
    /// pixels. `None` leaves it to `SMG_MM_TURBOJPEG`, read as the router
    /// reads it, strictly (an unreadable value refuses the pipeline, never
    /// passes as the default), for a launcher without the setting or one
    /// that was not given it.
    pub turbojpeg: Option<TurboJpegPolicy>,
}

/// The launcher spells a loader rule it was given as a flag with the flag's
/// own name (`--media-io-kwargs video.fps=2`); the environment rule carries
/// the variable's name instead (`VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic`).
const LOADER_FLAG_RULE: &str = "--media-io-kwargs ";

/// Whether the engine's default loader reads a reported rule: the environment
/// variable and a kwarg naming another loader swap it; a positive `video.fps`
/// thins its frames by duration, while a non-positive one is no rate to it
/// (vLLM's own default is `-1`) and a rate it cannot read counts as one; the
/// kwarg naming the default loader itself and the keys the launcher reports
/// for the loaders the engine registers for a processor class (`max_frames`,
/// `min_frames`, `temporal_patch_size`) it never reads, so they are no change
/// for its families.
fn default_loader_reads(entry: &str) -> bool {
    let Some(kwarg) = entry.trim().strip_prefix(LOADER_FLAG_RULE) else {
        return true;
    };
    match kwarg.split_once('=') {
        Some(("video.video_backend", loader)) => !loader.trim().eq_ignore_ascii_case("opencv"),
        Some(("video.fps", rate)) => match rate.trim().parse::<f64>() {
            Ok(rate) => rate > 0.0,
            Err(_) => true,
        },
        _ => false,
    }
}

/// Whether the engine's loader rules the launcher reported (the sampling keys
/// of the media kwargs an engine loader reads, a loader other than the
/// default; several joined by `; `) conflict with the spec: a spec that
/// samples the way the loader does would then sample a clip differently from
/// the engine's own server, so it is refused with the rules named; the
/// samplers that never followed the loader keep their rule, so the engine
/// starts as before. Which rules reach a spec depends on whose loader it
/// follows: the engine's default loader, which samples up to a frame budget
/// ([`FrameSampling::UpTo`]; [`FrameSampling::UpToThenRate`] takes that
/// loader's frames and resamples them), reads the environment variable and the
/// kwargs [`default_loader_reads`] names; a loader the engine registers for a
/// processor class reads every flag kwarg the launcher reports and never the
/// environment variable, which names the default loader alone, so a
/// fleet-wide environment setting must not keep such a family from starting;
/// an explicit `video.video_backend=opencv` swaps that loader for the default
/// one and is refused there, while a family on the default loader keeps it.
/// Three families follow such a loader: the stepped groups of the Qwen2-VL
/// line and of Qwen3-Omni ([`FrameSampling::SteppedGroups`]); the rate walk
/// of the GLM-5 family ([`FrameSampling::RateWalk`], whose loader reads `fps`,
/// `max_frames` and `temporal_patch_size` from the media kwargs); and the
/// rounded even spread of the Qwen3-VL family ([`FrameSampling::EvenRounded`],
/// whose loader reads `fps`, `min_frames` and `max_frames` from them, at a
/// default rate of its own, 2, the rate the pipeline picks at as well; the
/// preprocessor config's `fps` reaches neither side's picks, only the prompt
/// stamps of a clip without decoder timing). A key one of these loaders
/// ignores (`min_frames` for the walk, `temporal_patch_size` for the spread)
/// is refused with the others rather than telling the per-class loaders apart
/// by key. The interval walk ([`FrameSampling::Interval`]) is the walk of
/// such a loader as well, one that reads the rate alone of these keys: no
/// rule refuses it, and it follows the rate ([`interval_walk_start_fps`]).
fn loader_rule_conflict(
    rule: Option<&str>,
    spec_name: &str,
    sampling: FrameSampling,
) -> Option<String> {
    let rule = rule?;
    let reaches_the_spec = |entry: &&str| match sampling {
        FrameSampling::UpTo { .. } | FrameSampling::UpToThenRate { .. } => {
            default_loader_reads(entry)
        }
        FrameSampling::EvenRounded
        | FrameSampling::RateWalk { .. }
        | FrameSampling::SteppedGroups { .. } => entry.trim().starts_with(LOADER_FLAG_RULE),
        FrameSampling::Even | FrameSampling::Interval | FrameSampling::TemporalGroups { .. } => {
            false
        }
    };
    let conflicting: Vec<&str> = rule.split("; ").filter(reaches_the_spec).collect();
    if conflicting.is_empty() {
        return None;
    }
    Some(format!(
        "{} changes how the engine's loader samples a video, and the {spec_name} \
         pipeline samples the way the loader does; drop it or use --mm-processor \
         inprocess or redis",
        conflicting.join("; ")
    ))
}

/// The rate the reported loader rules state for the interval walk
/// ([`FrameSampling::Interval`]): the engine's loader for that walk reads the
/// `fps` of the media kwargs as its rate, so the engine's own server walks a
/// clip at the rate its start states, and the pipeline does the same. A value
/// that is no number inside the range a part's own rate is held to is no
/// rate: the walk keeps the spec's default, as under a start that states
/// none, and says so in one warning that names the key and the range. The
/// engine's own default, `-1`, alone gets no warning: it states no rate. No
/// other sampler takes a rate from the rules: [`loader_rule_conflict`]
/// refuses the loader-style ones, and the rest never followed a loader.
fn interval_walk_start_fps(rule: Option<&str>, sampling: FrameSampling) -> Option<f64> {
    if sampling != FrameSampling::Interval {
        return None;
    }
    let stated = rule?
        .split("; ")
        .find_map(|entry| {
            entry
                .trim()
                .strip_prefix(LOADER_FLAG_RULE)?
                .strip_prefix("video.fps=")
        })?
        .trim();
    match stated.parse::<f64>() {
        Ok(fps) if llm_multimodal::sample_fps_in_range(fps) => Some(fps),
        Ok(-1.0) => None,
        _ => {
            warn!(
                stated,
                "the video.fps of the engine's start is no rate from 0.2 to 5, the range the \
                 interval walk takes; the walk keeps the processor's default rate"
            );
            None
        }
    }
}

/// What set a modality's effective per-request item limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemLimitSource {
    /// The engine's `--limit-mm-per-prompt`.
    Engine,
    /// The servicer's `--mm-max-items`.
    Flag,
    /// `SMG_<MODALITY>_MAX_COUNT` in the environment.
    Env,
    /// The model spec's declared limit.
    Spec,
}

impl ItemLimitSource {
    fn describe(self, modality: Modality) -> String {
        match self {
            Self::Engine => "the engine's --limit-mm-per-prompt".to_string(),
            Self::Flag => "--mm-max-items".to_string(),
            Self::Env => format!(
                "SMG_{}_MAX_COUNT",
                modality.to_string().to_ascii_uppercase()
            ),
            Self::Spec => "the model spec".to_string(),
        }
    }
}

/// Whether this pipeline can be handed a video at all: the spec declares the
/// modality (a text-and-image derivative does not) and the effective limit
/// leaves room for one (`--limit-mm-per-prompt '{"video": 0}'`, image-only
/// serving, does not). Such a pipeline never samples a clip, so its engine's
/// loader rule cannot matter and a fleet-wide loader setting must not keep it
/// from starting.
fn serves_video(item_limits: &HashMap<Modality, ItemLimit>) -> bool {
    item_limits
        .get(&Modality::Video)
        .is_some_and(|limit| limit.limit > 0)
}

/// A modality's effective per-request item limit and what set it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ItemLimit {
    limit: usize,
    source: ItemLimitSource,
}

/// The per-request item limit of every modality the spec declares: the
/// pipeline's own limit (`--mm-max-items`, else the `SMG_*_MAX_COUNT`
/// environment override, else the spec's), never above the engine's
/// `--limit-mm-per-prompt` where that is known. The engine sizes its encoder
/// budget by its limit and its own server refuses above it, so this worker
/// must not accept more on its behalf.
fn effective_item_limits(
    spec_limits: &HashMap<Modality, usize>,
    engine_limits: &HashMap<Modality, usize>,
    max_items: Option<usize>,
    env_override: impl Fn(Modality) -> Option<usize>,
) -> HashMap<Modality, ItemLimit> {
    spec_limits
        .iter()
        .map(|(&modality, &spec_limit)| {
            let own = match (max_items, env_override(modality)) {
                (Some(limit), _) => ItemLimit {
                    limit,
                    source: ItemLimitSource::Flag,
                },
                (None, Some(limit)) => ItemLimit {
                    limit,
                    source: ItemLimitSource::Env,
                },
                (None, None) => ItemLimit {
                    limit: spec_limit,
                    source: ItemLimitSource::Spec,
                },
            };
            let effective = match engine_limits.get(&modality) {
                Some(&limit) if limit <= own.limit => ItemLimit {
                    limit,
                    source: ItemLimitSource::Engine,
                },
                _ => own,
            };
            (modality, effective)
        })
        .collect()
}

/// Refuse a request carrying more items of a modality than this worker
/// takes, before any fetch, naming the limit and what set it. A modality
/// without a limit here is left to the spec's own validation.
fn check_item_counts(
    items: &[WorkerMediaItem],
    limits: &HashMap<Modality, ItemLimit>,
) -> Result<(), WorkerMediaError> {
    let mut counts: Vec<(Modality, usize)> = Vec::new();
    for item in items {
        match counts
            .iter_mut()
            .find(|(modality, _)| *modality == item.modality)
        {
            Some((_, count)) => *count += 1,
            None => counts.push((item.modality, 1)),
        }
    }
    for (modality, count) in counts {
        let Some(limit) = limits.get(&modality) else {
            continue;
        };
        if count > limit.limit {
            return Err(WorkerMediaError::Invalid(format!(
                "media_refs carries {count} {modality} items, above this worker's limit of {} ({})",
                limit.limit,
                limit.source.describe(modality)
            )));
        }
    }
    Ok(())
}

/// One `media_refs` item, with the per-item hints the request carried, which
/// the pipeline applies and bounds as it does on the Router.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerMediaItem {
    pub modality: Modality,
    pub url: String,
    pub detail: Option<ImageDetail>,
    pub hints: MediaItemHints,
}

impl WorkerMediaItem {
    /// Construct a plain item without per-item image detail overrides or
    /// hints.
    pub fn new(modality: Modality, url: String) -> Self {
        Self {
            modality,
            url,
            detail: None,
            hints: MediaItemHints::default(),
        }
    }
}

/// Expanded prompt, primary SGLang inputs and additional modality batches.
pub type SglangMediaOutput = (
    Vec<u32>,
    sglang::MultimodalInputs,
    Vec<sglang::MultimodalInputs>,
);

pub use super::assemble::{
    SglangCompactBatch as WorkerSglangCompactBatch,
    SglangCompactOutput as WorkerSglangCompactOutput,
};

/// What the pipeline produced: the prompt with its anchors expanded, the
/// request's multimodal batches (the first is `mm_inputs`, the rest
/// `extra_mm_inputs`), and, when asked, the identity a PD prefill side returns
/// so the decode side is served without pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerMediaOutput {
    pub prompt_token_ids: Vec<u32>,
    pub batches: Vec<vllm::MultimodalInputs>,
    pub identity: Option<vllm::MediaIdentity>,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct EncoderPixelBudgetExhausted(String);

/// Plans buffers that coexist during managed preprocessing and native handoff.
struct EncoderPixels {
    dtype: EncoderDtype,
    copies: usize,
    reserve: Arc<dyn Fn(usize) -> Result<(), String> + Send + Sync>,
    planned: Arc<AtomicUsize>,
}

impl PreprocessAdmission for EncoderPixels {
    /// Apply the request's reservation to media fetched by the shared client.
    fn connector(&self, connector: &MediaConnector) -> Arc<MediaConnector> {
        let reserve = self.reserve.clone();
        Arc::new(connector.with_byte_reservation(move |bytes| reserve(bytes)))
    }

    /// Admit output before decoding images or allocating processor tensors.
    fn admit(
        &mut self,
        batches: &[MediaBatch],
        processors: &VisionProcessors,
        resizes_source_images: bool,
    ) -> anyhow::Result<()> {
        let mut resize_bytes = 0usize;
        let mut planned = 0usize;
        for batch in batches {
            let elements = match batch {
                MediaBatch::Images(images) => {
                    if resizes_source_images {
                        // The model's source resize is deferred until lazy decode.
                        for image in images {
                            let size = image.size();
                            resize_bytes = resize_bytes.saturating_add(
                                (size.width as usize)
                                    .saturating_mul(size.height as usize)
                                    .saturating_mul(8),
                            );
                        }
                    }
                    let processor = processors.image()?;
                    images.iter().try_fold(0usize, |total, image| {
                        let size = image.size();
                        let Some(elements) =
                            processor.image_input_elements(size.width, size.height)
                        else {
                            // Let preprocessing report the processor's own size refusal.
                            if matches!(
                                check_image_size_feature_budget(
                                    processor.as_ref(),
                                    std::slice::from_ref(image),
                                    None
                                ),
                                Ok(Some(_))
                            ) {
                                return Ok(total);
                            }
                            return Err(MultiModalError::Validation(format!(
                                "managed Encoder cannot plan {} image pixels at {}x{}",
                                processor.model_name(),
                                size.width,
                                size.height
                            )));
                        };
                        Ok::<_, MultiModalError>(total.saturating_add(elements))
                    })?
                }
                MediaBatch::Videos(videos) => {
                    // The decoded input and a sampled-frame copy can coexist.
                    // The processor separately reports the geometry of its output.
                    for video in videos {
                        let bytes = video.rgb_video().map_or_else(
                            || {
                                video
                                    .frames()
                                    .iter()
                                    .map(|frame| frame.as_bytes().len())
                                    .sum()
                            },
                            |rgb| rgb.frames.iter().map(|frame| frame.len).sum(),
                        );
                        resize_bytes = resize_bytes.saturating_add(bytes);
                    }
                    continue;
                }
                MediaBatch::Audios(_) => continue,
            };
            planned = planned.saturating_add(elements.saturating_mul(self.dtype.element_size()));
        }
        self.reserve_bytes(resize_bytes.saturating_add(planned.saturating_mul(self.copies)))?;
        self.planned.store(planned, Ordering::Relaxed);
        Ok(())
    }

    /// Account for model-planned video output before patch and resize allocations.
    fn video_memory(&self) -> Option<VideoMemoryReservation> {
        let reserve = self.reserve.clone();
        let planned = self.planned.clone();
        let width = self.dtype.element_size();
        let copies = self.copies;
        Some(Arc::new(move |buffer| match buffer {
            VideoBuffer::OutputElements(elements) => {
                let bytes = elements.saturating_mul(width);
                reserve(bytes.saturating_mul(copies))?;
                planned.fetch_add(bytes, Ordering::Relaxed);
                Ok(())
            }
            VideoBuffer::ScratchBytes(bytes) => reserve(bytes),
        }))
    }
}

impl EncoderPixels {
    /// Reconcile the plan with the assembled size before allocating SHM or inline IPC.
    fn admit_artifact(&self, bytes: usize) -> anyhow::Result<()> {
        self.reserve_bytes(
            bytes
                .saturating_sub(self.planned.load(Ordering::Relaxed))
                .saturating_mul(self.copies),
        )
    }

    /// Preserve the overload classification when admission fails.
    fn reserve_bytes(&self, bytes: usize) -> anyhow::Result<()> {
        (self.reserve)(bytes).map_err(|message| EncoderPixelBudgetExhausted(message).into())
    }
}

/// Why a request was refused or failed, by whose fault.
#[derive(Debug, thiserror::Error)]
pub enum WorkerMediaError {
    /// The caller's: a bad reference, a prompt the anchors do not fit, more
    /// media than the model takes.
    #[error("{0}")]
    Invalid(String),
    /// This managed encoder has insufficient CPU bytes to admit the request.
    #[error("{0}")]
    ResourceExhausted(String),
    /// The media the request names failed, by whose fault (see
    /// [`WorkerMediaFault`]): the request's own (a host that cannot be
    /// resolved or refuses the connection, its 4xx, a payload that is not the
    /// media it claims to be or is over a size cap) or its host's for now (a
    /// fetch that ran out of its budget, a 5xx, a broken transfer). Neither
    /// is this worker's; the Router answers the request's own a 400 and its
    /// host's a 502, under `code`.
    #[error("{message}")]
    Media {
        fault: WorkerMediaFault,
        /// How the public API names the failure (see [`MediaErrorCode`]).
        code: MediaErrorCode,
        message: String,
    },
    /// This worker's own: a pipeline failure, a decode task that died, a
    /// scratch file or decoder process that failed on this side (see
    /// [`MediaFault::Internal`]).
    #[error("{0}")]
    Internal(String),
}

/// Why the pipeline refuses a model it has no spec for, in the terms an
/// operator acts on: the model type and architectures from its config and
/// the served name first, then the families the pipeline supports and the
/// modes that would start the deployment; the loader's path (often a cache
/// directory under a streaming loader) last.
fn unsupported_model_message(
    settings: &WorkerMediaSettings,
    config: &serde_json::Value,
    supported: &[&str],
) -> String {
    let model_type = config
        .get("model_type")
        .and_then(|value| value.as_str())
        .unwrap_or("unknown");
    let architectures: Vec<&str> = config
        .get("architectures")
        .and_then(|value| value.as_array())
        .map(|values| values.iter().filter_map(|value| value.as_str()).collect())
        .unwrap_or_default();
    let mut facts = Vec::new();
    if !architectures.is_empty() {
        facts.push(format!("architectures [{}]", architectures.join(", ")));
    }
    if let Some(served) = settings
        .served_model_name
        .as_deref()
        .filter(|served| *served != settings.model_id)
    {
        facts.push(format!("served as {served:?}"));
    }
    let facts = if facts.is_empty() {
        String::new()
    } else {
        format!(" ({})", facts.join(", "))
    };
    let mut supported: Vec<&str> = supported.to_vec();
    supported.sort_unstable();
    format!(
        "multimodal processing is not supported for model_type {model_type:?}{facts}; the smg \
         pipeline supports: {}; use --mm-processor inprocess or redis to process media with \
         the engine's own processors, or off (model path: {})",
        supported.join(", "),
        settings.model_id
    )
}

/// The pipeline for one served model.
pub struct WorkerMediaPipeline {
    components: MultimodalComponents,
    model_id: String,
    model_dir: String,
    tokenizer: Arc<dyn TokenizerTrait>,
    assembly: VllmAssembly,
    spec_name: &'static str,
    sglang_identity_key: Option<String>,
    pixel_format: PixelFormat,
    max_item_bytes: Option<usize>,
    item_limits: HashMap<Modality, ItemLimit>,
    encoder_budget: Option<usize>,
}

impl WorkerMediaPipeline {
    /// Load the model's configs, resolve its spec and check the pixel format
    /// against it. Fails for a model the pipeline does not support, and for
    /// `RawU8` on a processor that produces normalized floats, not pixels.
    pub async fn new(
        settings: WorkerMediaSettings,
        tokenizer: Arc<dyn TokenizerTrait>,
    ) -> anyhow::Result<Self> {
        Self::new_for_runtime(settings, tokenizer, RuntimeType::Vllm).await
    }

    /// Load native SGLang media processing with its checkpoint-specific resize contract.
    pub async fn new_sglang(
        settings: WorkerMediaSettings,
        tokenizer: Arc<dyn TokenizerTrait>,
    ) -> anyhow::Result<Self> {
        Self::new_for_runtime(settings, tokenizer, RuntimeType::Sglang).await
    }

    /// Resolve engine-specific preprocessing once, before any requests are admitted.
    async fn new_for_runtime(
        settings: WorkerMediaSettings,
        tokenizer: Arc<dyn TokenizerTrait>,
        runtime: RuntimeType,
    ) -> anyhow::Result<Self> {
        // The servicer runs requests concurrently already, so each request's
        // preprocessing stays on its own thread unless an operator sized a pool.
        let parallelism = if std::env::var_os(POOL_THREADS_ENV).is_some() {
            Parallelism::default_pool()
        } else {
            Parallelism::Inline
        };
        if let Err(in_force) = configure_parallelism(parallelism) {
            if in_force != parallelism {
                warn!(
                    ?in_force,
                    ?parallelism,
                    "multimodal preprocessing parallelism was configured before this pipeline"
                );
            }
        }
        super::report_jpeg_decoder();
        // The launcher's policy, else `SMG_MM_TURBOJPEG` read strictly: the
        // lazily resolved process settings would read an unreadable value as
        // the default, the one misreading this policy must not have.
        let turbojpeg = match settings.turbojpeg {
            Some(policy) => policy,
            None => super::settings::turbojpeg_policy_from_env()?,
        };
        super::enforce_jpeg_decoder_policy(turbojpeg)?;
        let config_registry = Arc::new(MultimodalConfigRegistry::new());
        let loaded = config_registry
            .get_or_load(CONFIG_KEY, &settings.model_dir)
            .await?;
        let loaded = match apply_processor_kwargs(&loaded, &settings.processor_kwargs)? {
            Some(overridden) => {
                let overridden = Arc::new(overridden);
                config_registry.insert(CONFIG_KEY.to_string(), overridden.clone());
                overridden
            }
            None => loaded,
        };
        let model_registry = Arc::new(ModelRegistry::default());
        // A family whose processor in this engine reads other than its
        // configs say takes that reading through its preprocessor configs,
        // laid over here as the router lays them per request, with what the
        // engine's loader did to the images ahead of this pipeline.
        let overlay = model_registry
            .lookup(&ModelMetadata {
                model_id: &settings.model_id,
                tokenizer: &RegistryTokenizer(tokenizer.as_ref()),
                config: &loaded.config,
            })
            .and_then(|spec| {
                loaded.runtime_overlay(
                    spec,
                    runtime,
                    Some(settings.processor_kwargs.contains_key("do_resize")),
                )
            });
        let loaded = match overlay {
            Some(overridden) => {
                let overridden = Arc::new(overridden);
                config_registry.insert(CONFIG_KEY.to_string(), overridden.clone());
                overridden
            }
            None => loaded,
        };
        let (spec_name, spec_limits, video_sampling, vision_processors) = {
            let adapter = RegistryTokenizer(tokenizer.as_ref());
            let metadata = ModelMetadata {
                model_id: &settings.model_id,
                tokenizer: &adapter,
                config: &loaded.config,
            };
            let spec = model_registry.lookup(&metadata).ok_or_else(|| {
                anyhow::anyhow!(unsupported_model_message(
                    &settings,
                    &loaded.config,
                    &model_registry.spec_names()
                ))
            })?;
            anyhow::ensure!(
                runtime_reads_format(RuntimeType::Vllm, spec.encoder_input_format()),
                "the {} spec preprocesses media into a format vLLM does not read; serve this \
                 model's media with --mm-processor inprocess",
                spec.name()
            );
            let limits = spec.modality_limits(&metadata).map_err(|error| {
                anyhow::anyhow!("reading the {} spec's media limits: {error}", spec.name())
            })?;
            (
                spec.name(),
                limits,
                spec.video_frame_sampling(),
                loaded.vision_processors(spec),
            )
        };
        let item_limits = effective_item_limits(
            &spec_limits,
            &settings.engine_item_limits,
            settings.max_items,
            modality_limit_override,
        );
        // Both reads of the loader rule stand behind this one test: a
        // pipeline that is never handed a video walks no clip, so the rate
        // its start states is not read and a dropped one draws no warning.
        let video_start_fps = if serves_video(&item_limits) {
            if let Some(message) = loader_rule_conflict(
                settings.video_loader_rule.as_deref(),
                spec_name,
                video_sampling,
            ) {
                anyhow::bail!(message);
            }
            interval_walk_start_fps(settings.video_loader_rule.as_deref(), video_sampling)
        } else {
            None
        };
        // The processors of the modalities the pipeline serves are built here,
        // so a preprocessor config they cannot serve stops the engine's start
        // rather than failing its requests.
        if item_limits
            .get(&Modality::Image)
            .is_some_and(|limit| limit.limit > 0)
        {
            vision_processors.image()?;
        }
        if serves_video(&item_limits) {
            vision_processors.video()?;
        }
        if settings.pixel_format == PixelFormat::RawU8 {
            let emits_pixel_bytes = vision_processors
                .image()
                .is_ok_and(|processor| processor.emits_pixel_bytes());
            anyhow::ensure!(
                emits_pixel_bytes,
                "the {spec_name} processor produces normalized floats, not the raw pixels an \
                 engine that normalizes on device takes; start the engine with \
                 --mm-device-do-normalize=false or use --mm-processor inprocess"
            );
        }
        // The worker fetches the client-supplied media URLs the router
        // forwards: the engine's own allow-list bounds the hosts by name, and
        // the address policy refuses private origins unless the worker's
        // environment allows them (a worker has no flags of its own).
        let connector_config = MediaConnectorConfig {
            allowed_domains: settings.allowed_domains.clone(),
            allow_private_hosts: mm_settings().allow_private_media_hosts.value,
            allowed_local_media_path: None,
            fetch_timeout: settings.fetch_timeout,
            video_fetch_timeout: settings.video_fetch_timeout,
            fetch_retry: settings.fetch_retry,
        };
        // The line shows the allow-list as the connector enforces it (trimmed,
        // a list with no names being none), not as it was spelled.
        info!(
            allowed_media_domains =
                ?llm_multimodal::effective_allowed_domains(connector_config.allowed_domains.as_deref()),
            allow_private_media_hosts = connector_config.allow_private_hosts,
            fetch_max_retries = connector_config.fetch_retry.max_retries,
            "media fetch policy for worker-side processing"
        );
        let connector = build_with(
            || crate::server::http_client_builder().timeout(Duration::from_secs(30)),
            false,
            "media HTTP client",
            |client| MediaConnector::new(client, connector_config.clone()),
        )
        .map_err(anyhow::Error::msg)
        .context("building the media connector")?;
        let components = MultimodalComponents {
            media_connector: Arc::new(connector),
            model_registry,
            config_registry,
            pixel_cache: pixel_cache_with_budget(mm_settings().pixel_cache_mb.value),
            // The same numbers for the spec's validation of the plan, so
            // nothing downstream loosens what the engine takes.
            modality_limit_overrides: item_limits
                .iter()
                .map(|(&modality, limit)| (modality, limit.limit))
                .collect(),
            processing: MmProcessingMode::Worker,
            drain_fetches_on_error: true,
            inflight: None,
            video_frame_budget: settings.video_frame_budget,
            video_start_fps,
            // The worker processes its own requests' media: no router's
            // mode applies.
            pixels_go_to: WorkerType::Regular,
            policy_registry: None,
        };
        // Only processors with a pixel-less Decode metadata contract advertise reuse.
        let sglang_identity_key = if spec_name == "glm53_flash"
            || (spec_name == "minimax_m3" && runtime == RuntimeType::Sglang)
        {
            let mut hash = blake3::Hasher::new();
            hash.update(b"sglang-media-identity-v1");
            let mut config = serde_json::json!({
                "image": loaded.preprocessor_config,
                "video": loaded.video_preprocessor_config,
                "dtype": settings.encoder_dtype,
                "format": format!("{:?}", settings.pixel_format),
                "frames": settings.video_frame_budget,
                "model": loaded.config,
                "jpeg": format!("{turbojpeg:?}"),
                "max_items": settings.max_items,
                "max_item_bytes": settings.max_item_bytes,
                "allowed_domains": settings.allowed_domains,
                "allow_private_hosts": mm_settings().allow_private_media_hosts.value,
                "effective_limits": item_limits.iter().map(|(m, n)| (format!("{m:?}"), n.limit)).collect::<std::collections::BTreeMap<_, _>>(),
                "encoder_budget": settings.encoder_budget,
                "limits": settings.engine_item_limits.iter().map(|(m, n)| (format!("{m:?}"), *n)).collect::<std::collections::BTreeMap<_, _>>(),
            });
            config.sort_all_objects();
            hash.update(config.to_string().as_bytes());
            let tokenizer_dir = settings
                .tokenizer_dir
                .as_deref()
                .unwrap_or(&settings.model_dir);
            let mut complete = true;
            for name in ["tokenizer.json", "tokenizer_config.json"] {
                match tokio::fs::read(std::path::Path::new(tokenizer_dir).join(name)).await {
                    Ok(bytes) => {
                        hash.update(&(bytes.len() as u64).to_le_bytes());
                        hash.update(&bytes);
                    }
                    Err(error) => {
                        tracing::info!(
                            file = name,
                            %error,
                            "Tokenizer fingerprint unavailable; P/D media identity reuse disabled"
                        );
                        complete = false;
                    }
                }
            }
            complete.then(|| hash.finalize().to_hex().to_string())
        } else {
            None
        };
        Ok(Self {
            sglang_identity_key,
            components,
            model_id: settings.model_id,
            model_dir: settings.model_dir,
            tokenizer,
            assembly: VllmAssembly {
                encoder_dtype: settings.encoder_dtype.into(),
                device_normalizes: settings.pixel_format == PixelFormat::RawU8,
                // In-process: the batches never leave this process as protos.
                shm_enabled: false,
                shm_min_bytes: usize::MAX,
            },
            spec_name,
            pixel_format: settings.pixel_format,
            max_item_bytes: settings.max_item_bytes,
            item_limits,
            encoder_budget: settings.encoder_budget,
        })
    }

    /// Fingerprint for the supported pixel-less SGLang Decode contract.
    pub fn sglang_identity_key(&self) -> Option<&str> {
        self.sglang_identity_key.as_deref()
    }

    /// The model spec the pipeline resolved (`qwen3_vl`, `llama4`, ...).
    pub fn spec_name(&self) -> &'static str {
        self.spec_name
    }

    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    /// The per-request item limits in force and what set each, for the
    /// startup log: `image=8 (the engine's --limit-mm-per-prompt), ...`.
    pub fn item_limits_summary(&self) -> String {
        let mut limits: Vec<String> = self
            .item_limits
            .iter()
            .map(|(modality, limit)| {
                format!(
                    "{modality}={} ({})",
                    limit.limit,
                    limit.source.describe(*modality)
                )
            })
            .collect();
        limits.sort();
        limits.join(", ")
    }

    /// The engine's video frame budget the pipeline samples under, if known.
    pub fn video_frame_budget(&self) -> Option<usize> {
        self.components.video_frame_budget
    }

    /// The engine's encoder budget the pipeline holds each item to, if known.
    pub fn encoder_budget(&self) -> Option<usize> {
        self.encoder_budget
    }

    /// Process one request's references against its prompt, which carries
    /// one un-expanded anchor token per item as the Router sent it.
    pub async fn process(
        &self,
        prompt_token_ids: Vec<u32>,
        items: Vec<WorkerMediaItem>,
        want_identity: bool,
    ) -> Result<WorkerMediaOutput, WorkerMediaError> {
        let output = self
            .process_inputs(
                prompt_token_ids,
                items,
                RuntimeType::Vllm,
                self.assembly.image_wire_dtype(),
            )
            .await?;
        let data = assemble_vllm_batches_with(output.intermediate, &self.assembly)
            .map_err(classify_assembly)?;
        let (first, extras) = data.into_protos();
        let identity = want_identity.then(|| vllm::MediaIdentity {
            prompt_token_ids: output.expanded_token_ids.clone(),
            mm_inputs: vllm_mm_identity(&first),
            extra_mm_inputs: extras.iter().filter_map(vllm_mm_identity).collect(),
        });
        let mut batches = Vec::with_capacity(1 + extras.len());
        batches.push(first);
        batches.extend(extras);
        Ok(WorkerMediaOutput {
            prompt_token_ids: output.expanded_token_ids,
            batches,
            identity,
        })
    }

    /// Run the shared fetch, sampling and token expansion pipeline, then
    /// encode SGLang's processor output rather than vLLM's feature contract.
    pub async fn process_sglang(
        &self,
        prompt_token_ids: Vec<u32>,
        items: Vec<WorkerMediaItem>,
    ) -> Result<SglangMediaOutput, WorkerMediaError> {
        self.process_sglang_with_wire_dtype(Some(prompt_token_ids), items, None)
            .await
    }

    /// Upper bound of the pixel cache and idle processor buffers on the host.
    pub fn host_cache_capacity_bytes(&self) -> usize {
        self.components
            .pixel_cache
            .as_ref()
            .map_or(0, |cache| cache.max_bytes())
            .saturating_add(llm_multimodal::buffer_pool::idle_capacity_bytes())
    }

    /// Preprocess items for Managed E into compact metadata + zero-copy `/dev/shm` (or inline)
    /// pixel bytes with Rust BLAKE3 item hashes, avoiding protobuf pixel serialization.
    /// Returns the artifact and the host bytes to retain during its native handoff.
    pub async fn process_sglang_encoder_compact(
        &self,
        items: Vec<WorkerMediaItem>,
        max_artifact_bytes: usize,
        tp_size: usize,
        reserve: impl Fn(usize) -> Result<(), String> + Send + Sync + 'static,
    ) -> Result<(SglangCompactOutput, usize), WorkerMediaError> {
        let item_options: Vec<CompactItemOptions> = items
            .iter()
            .map(|item| CompactItemOptions {
                modality: Some(item.modality),
                detail: item.detail,
            })
            .collect();
        let dtype = super::serialize::wire_dtype(&self.assembly.encoder_dtype, true);
        // The wire can coexist with a float processor output or a native copy per rank.
        let copies = (1 + 4usize.div_ceil(dtype.element_size())).max(1 + tp_size);
        let mut pixels = EncoderPixels {
            dtype,
            copies,
            reserve: Arc::new(reserve),
            planned: Arc::new(AtomicUsize::new(0)),
        };
        let output = self
            .process_inputs_inner(
                None,
                items,
                RuntimeType::Sglang,
                self.assembly.image_wire_dtype(),
                Some(&mut pixels),
            )
            .await?;
        let encoder_dtype = self.assembly.encoder_dtype.clone();
        let spec_name = self.spec_name;
        let span = tracing::Span::current();
        on_pool_unrecorded(move || -> anyhow::Result<_> {
            let _entered = span.enter();
            let compact = assemble_sglang_compact_batches(
                output.intermediate,
                &encoder_dtype,
                spec_name,
                &item_options,
                max_artifact_bytes,
                |size| pixels.admit_artifact(size),
            )?;
            // SHM shares one source buffer and allows a materialized copy per
            // rank. Inline IPC also holds serialized and writable input copies.
            let native_copies = if compact.inline_pixels.is_some() {
                4 * tp_size
            } else {
                1 + tp_size
            };
            let wire_bytes = compact
                .batches
                .last()
                .map_or(0, |batch| batch.pixel_offset + batch.pixel_nbytes);
            let handoff_bytes = wire_bytes.saturating_mul(native_copies);
            Ok((compact, handoff_bytes))
        })
        .await
        .map_err(|error| WorkerMediaError::Internal(format!("media assembly task: {error}")))?
        .map_err(|error| {
            if error.is::<EncoderPixelBudgetExhausted>() {
                return classify(error);
            }
            WorkerMediaError::Invalid(format!("{error:#}"))
        })
    }

    /// Share SGLang assembly while applying a visual dtype only when explicitly supplied.
    async fn process_sglang_with_wire_dtype(
        &self,
        prompt_token_ids: Option<Vec<u32>>,
        items: Vec<WorkerMediaItem>,
        image_wire_dtype: Option<EncoderDtype>,
    ) -> Result<SglangMediaOutput, WorkerMediaError> {
        let output = self
            .process_inputs_inner(
                prompt_token_ids,
                items,
                RuntimeType::Sglang,
                image_wire_dtype,
                None,
            )
            .await?;
        let dtype = self.assembly.encoder_dtype.clone();
        let span = tracing::Span::current();
        let inputs = on_pool_unrecorded(move || {
            let _entered = span.enter();
            assemble_sglang_batches(output.intermediate, &dtype).map(|data| data.into_protos())
        })
        .await
        .map_err(|error| WorkerMediaError::Internal(format!("media assembly task: {error}")))?
        .map_err(|error| WorkerMediaError::Invalid(format!("{error:#}")))?;
        Ok((output.expanded_token_ids, inputs.0, inputs.1))
    }

    /// Fetch and expand media using the destination engine's format and alpha policy.
    async fn process_inputs(
        &self,
        prompt_token_ids: Vec<u32>,
        items: Vec<WorkerMediaItem>,
        runtime: RuntimeType,
        image_wire_dtype: Option<EncoderDtype>,
    ) -> Result<super::MultimodalOutput, WorkerMediaError> {
        self.process_inputs_inner(
            Some(prompt_token_ids),
            items,
            runtime,
            image_wire_dtype,
            None,
        )
        .await
    }

    /// Shared fetch, placeholder synthesis/validation, and preprocessing core.
    async fn process_inputs_inner(
        &self,
        prompt_token_ids: Option<Vec<u32>>,
        items: Vec<WorkerMediaItem>,
        runtime: RuntimeType,
        image_wire_dtype: Option<EncoderDtype>,
        pixels: Option<&mut dyn PreprocessAdmission>,
    ) -> Result<super::MultimodalOutput, WorkerMediaError> {
        if items.is_empty() {
            return Err(WorkerMediaError::Invalid(
                "media_refs is set but carries no items".to_string(),
            ));
        }
        check_item_counts(&items, &self.item_limits)?;
        let parts = items
            .into_iter()
            .enumerate()
            .map(|(index, item)| self.part(index, item))
            .collect::<Result<Vec<_>, _>>()?;
        let plan = MediaPlan::new(parts);
        let tokenizer = self.tokenizer.as_ref();
        // This worker holds requests to its own engine's limits through the
        // components' limit overrides; there is no fleet to consult here.
        let placeholders = prepare_placeholder_tokens(
            &plan,
            &self.model_id,
            tokenizer,
            &self.components,
            CONFIG_KEY,
            &self.model_dir,
            &HashMap::new(),
            |format| runtime_reads_format(runtime, format),
        )
        .await
        .map_err(|error| WorkerMediaError::Invalid(format!("{error:#}")))?;
        let prompt_token_ids = match prompt_token_ids {
            Some(ids) => ids,
            None => synthesize_anchor_token_ids(&plan, &placeholders, tokenizer)?,
        };
        validate_rendered_media_anchors(&plan, &placeholders, tokenizer, &prompt_token_ids)
            .map_err(|error| WorkerMediaError::Invalid(format!("{error:#}")))?;
        // Follow the destination engine's image loader. SGLang drops alpha,
        // while vLLM composites over white; model overrides still apply.
        let output = process_multimodal_plan_with_admission(
            plan,
            &self.model_id,
            tokenizer,
            prompt_token_ids,
            &self.components,
            CONFIG_KEY,
            &self.model_dir,
            image_wire_dtype,
            // In-process: the tensors ride no gRPC message of this worker's
            // own; the framing of the hop that carries them answers.
            None,
            super::transparency::runtime_transparency_policy(runtime),
            // Its configs carry the overlay of its runtime from its build.
            None,
            self.encoder_budget,
            pixels,
        )
        .await
        .map_err(classify)?;
        Ok(output)
    }

    /// The content part for one item, with the checks the Python servicer
    /// makes before fetching: a scheme this worker fetches, an inline payload
    /// under the cap, a modality the pipeline takes. The cap's message names
    /// the worker as the flag's owner: the router relays the refusal in its
    /// 400, and its own per-item input bound (`SMG_*_MAX_INPUT_BYTES`, 256 MiB
    /// by default) is checked earlier with a message of its own, so a reader
    /// of either knows which launcher to set. The item's hints become the
    /// part's, as the Router's request would have carried them; a sampling
    /// rate on an image is refused, since an image part has none.
    fn part(
        &self,
        index: usize,
        item: WorkerMediaItem,
    ) -> Result<MediaContentPart, WorkerMediaError> {
        let scheme = item
            .url
            .split_once(':')
            .map(|(scheme, _)| scheme.to_ascii_lowercase())
            .unwrap_or_default();
        if !SCHEMES.split(',').any(|allowed| allowed == scheme) {
            return Err(WorkerMediaError::Invalid(format!(
                "media_refs[{index}]: unsupported url scheme {scheme:?}; this worker fetches {SCHEMES}"
            )));
        }
        if let (Some(cap), Some(size)) = (self.max_item_bytes, data_url_payload_bytes(&item.url)) {
            if size > cap {
                // The request's own media, under the code the pipeline answers
                // for a payload over a size cap.
                return Err(WorkerMediaError::Media {
                    fault: WorkerMediaFault::Client,
                    code: MediaErrorCode::TooLarge,
                    message: format!(
                        "media_refs[{index}]: inline payload is {size} bytes, above the \
                         {cap}-byte cap (the worker's --mm-max-item-bytes)"
                    ),
                });
            }
        }
        let hints = item.hints;
        Ok(match item.modality {
            Modality::Image if hints.fps.is_some() => {
                return Err(WorkerMediaError::Invalid(format!(
                    "media_refs[{index}]: fps is a video hint; an image takes max_long_side_pixel \
                     alone"
                )));
            }
            Modality::Image => MediaContentPart::ImageUrl {
                url: Arc::new(item.url),
                detail: item.detail,
                max_long_side_pixel: hints.max_long_side_pixel,
                uuid: None,
            },
            Modality::Video => MediaContentPart::VideoUrl {
                url: Arc::new(item.url),
                detail: item.detail,
                uuid: None,
                fps: hints.fps,
                max_long_side_pixel: hints.max_long_side_pixel,
            },
            other => {
                return Err(WorkerMediaError::Invalid(format!(
                    "media_refs[{index}]: unsupported modality {other}"
                )));
            }
        })
    }
}

/// Synthesize one anchor token per media item in `plan` using the model spec's
/// resolved placeholder tokens so Managed E does not depend on `hf_config` heuristics.
fn synthesize_anchor_token_ids(
    plan: &MediaPlan,
    placeholders: &super::plan::PlaceholderTokens,
    tokenizer: &dyn TokenizerTrait,
) -> Result<Vec<u32>, WorkerMediaError> {
    if placeholders.is_worker_only() {
        return Err(WorkerMediaError::Invalid(
            "managed encoder requires a registered multimodal model spec".to_string(),
        ));
    }
    let mut token_ids = Vec::with_capacity(plan.parts().len());
    for part in plan.parts() {
        let modality = match part {
            MediaContentPart::ImageUrl { .. }
            | MediaContentPart::ImageBase64 { .. }
            | MediaContentPart::ImageData { .. } => Modality::Image,
            MediaContentPart::VideoUrl { .. } | MediaContentPart::VideoData { .. } => {
                Modality::Video
            }
            _ => {
                return Err(WorkerMediaError::Invalid(
                    "managed encoder supports images and videos only".to_string(),
                ));
            }
        };
        let anchor = placeholders.get(modality).ok_or_else(|| {
            WorkerMediaError::Invalid(format!("missing resolved {modality} placeholder token"))
        })?;
        let token_id = tokenizer.token_to_id(anchor).ok_or_else(|| {
            WorkerMediaError::Invalid(format!(
                "{modality} placeholder token '{anchor}' is missing from the tokenizer vocabulary"
            ))
        })?;
        token_ids.push(token_id);
    }
    Ok(token_ids)
}

/// The model's configs with `kwargs` laid over each preprocessor config, or
/// `None` when there are none. A key the config has no field for is refused:
/// the engine's own processor would have honoured it, this pipeline cannot.
fn apply_processor_kwargs(
    loaded: &MultimodalModelConfig,
    kwargs: &serde_json::Map<String, serde_json::Value>,
) -> anyhow::Result<Option<MultimodalModelConfig>> {
    if kwargs.is_empty() {
        return Ok(None);
    }
    let known = match serde_json::to_value(PreProcessorConfig::default()) {
        Ok(serde_json::Value::Object(fields)) => fields,
        _ => serde_json::Map::new(),
    };
    let mut unknown: Vec<&str> = kwargs
        .keys()
        .map(String::as_str)
        .filter(|key| !known.contains_key(*key))
        .collect();
    unknown.sort_unstable();
    anyhow::ensure!(
        unknown.is_empty(),
        "the smg media processor does not take mm_processor_kwargs {unknown:?}; drop them or \
         use --mm-processor inprocess"
    );
    let overlay = |config: &PreProcessorConfig| -> anyhow::Result<PreProcessorConfig> {
        let mut value =
            serde_json::to_value(config).context("serializing the preprocessor config")?;
        if let serde_json::Value::Object(fields) = &mut value {
            for (key, kwarg) in kwargs {
                fields.insert(key.clone(), kwarg.clone());
            }
        }
        serde_json::from_value(value)
            .context("mm_processor_kwargs do not fit the preprocessor config")
    };
    Ok(Some(MultimodalModelConfig::new(
        loaded.config.clone(),
        overlay(&loaded.preprocessor_config)?,
        loaded
            .video_preprocessor_config
            .as_ref()
            .map(overlay)
            .transpose()?,
    )))
}

/// Whose fault a pipeline failure is, from the typed error in its chain: a
/// fetch or decode failure is the media's, by the connector's own reading of
/// it (the request's, or its host's for now) and under the connector's code
/// (the verdict the router-side pipeline answers directly, see
/// `multimodal::processing_failed_response`); an image size or preprocessing
/// transform refusal (other than allocator or CPU-budget refusal) is the
/// request's media too; a bad part or a prompt the anchors do not fit or an
/// item above the engine's encoder budget the caller's; anything else ours.
fn classify(error: anyhow::Error) -> WorkerMediaError {
    let message = format!("{error:#}");
    if error.chain().any(|cause| {
        cause.is::<EncoderPixelBudgetExhausted>()
            || matches!(
                cause.downcast_ref::<TransformError>(),
                Some(TransformError::CpuBudgetExhausted(_))
            )
    }) {
        return WorkerMediaError::ResourceExhausted(message);
    }
    if error
        .chain()
        .any(|cause| cause.downcast_ref::<ItemOverEncoderBudget>().is_some())
    {
        return WorkerMediaError::Invalid(message);
    }
    if let Some(fetch) = media_verdict(&error) {
        if matches!(fetch, MediaConnectorError::InputBudgetExhausted(_)) {
            return WorkerMediaError::ResourceExhausted(message);
        }
        return classify_fetch(fetch, message);
    }
    // The request's media, as a decoder's refusal of it is.
    if super::process::ImageSizeRefused::is(&error) {
        return WorkerMediaError::Media {
            fault: WorkerMediaFault::Client,
            code: MediaErrorCode::InvalidRequest,
            message,
        };
    }
    // Preserve typed transform refusals (e.g. aspect ratio or video frame
    // shape mismatches) as client media faults instead of falling through to
    // 500 Internal; allocator refusal remains internal.
    if let Some(transform) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<TransformError>())
    {
        return match transform {
            TransformError::ReserveRefused(_) => WorkerMediaError::Internal(message),
            TransformError::CpuBudgetExhausted(_) => WorkerMediaError::ResourceExhausted(message),
            TransformError::DecodedTooLarge { .. } => WorkerMediaError::Media {
                fault: WorkerMediaFault::Client,
                code: MediaErrorCode::TooLarge,
                message,
            },
            TransformError::InvalidShape { .. }
            | TransformError::EmptyBatch
            | TransformError::InconsistentShapes
            | TransformError::ShapeError(_) => WorkerMediaError::Media {
                fault: WorkerMediaFault::Client,
                code: MediaErrorCode::InvalidRequest,
                message,
            },
        };
    }
    match error
        .chain()
        .find_map(|cause| cause.downcast_ref::<MultiModalError>())
    {
        Some(MultiModalError::UnsupportedContent(_) | MultiModalError::Validation(_)) => {
            WorkerMediaError::Invalid(message)
        }
        // A tracker task that died, or nothing typed at all.
        Some(MultiModalError::Join(_) | MultiModalError::Media(_)) | None => {
            WorkerMediaError::Internal(message)
        }
    }
}

/// Whose fault an assembly error is: the typed refusal of normalized floats
/// by a worker that normalizes on device is the request's (the client can
/// send images the processor gives as bytes), as the router-side pipeline
/// answers it; anything else in assembly is ours.
fn classify_assembly(error: anyhow::Error) -> WorkerMediaError {
    let message = format!("{error:#}");
    if error
        .chain()
        .any(|cause| cause.is::<FloatsForDeviceNormalization>())
    {
        WorkerMediaError::Invalid(message)
    } else {
        WorkerMediaError::Internal(message)
    }
}

fn classify_fetch(error: &MediaConnectorError, message: String) -> WorkerMediaError {
    let fault = match error.fault() {
        MediaFault::Client => WorkerMediaFault::Client,
        MediaFault::Transient => WorkerMediaFault::Transient,
        MediaFault::Internal => return WorkerMediaError::Internal(message),
    };
    WorkerMediaError::Media {
        fault,
        code: error.code(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use llm_tokenizer::MockTokenizer;

    use super::{super::process::VideoDecoderUnavailable, *};

    /// Set to a non-empty value where the video tools must be installed (CI sets
    /// it on the shards that install ffmpeg): the tests that decode a clip then
    /// fail, instead of skipping, when ffmpeg or ffprobe is missing. The
    /// multimodal crate's tests read the same variable.
    const REQUIRE_VIDEO_TOOLS: &str = "SMG_REQUIRE_VIDEO_TOOLS";

    /// Whether ffmpeg and ffprobe run on this host. Where they do not, a failure
    /// under [`REQUIRE_VIDEO_TOOLS`], else a skip said on stderr; the multimodal
    /// crate's test support carries the same rule.
    #[expect(
        clippy::print_stderr,
        reason = "a skip says so; the harness shows it under --nocapture"
    )]
    fn video_tools_available() -> bool {
        let runs = |tool: &str| {
            Command::new(tool)
                .arg("-version")
                .output()
                .is_ok_and(|out| out.status.success())
        };
        if runs("ffmpeg") && runs("ffprobe") {
            return true;
        }
        let required = std::env::var_os(REQUIRE_VIDEO_TOOLS).is_some_and(|value| !value.is_empty());
        assert!(
            !required,
            "ffmpeg or ffprobe is not installed, and {REQUIRE_VIDEO_TOOLS} is set"
        );
        eprintln!(
            "ffmpeg or ffprobe is not installed: skipping; the tests that need no clip still run"
        );
        false
    }

    fn limits(pairs: &[(Modality, usize)]) -> HashMap<Modality, usize> {
        pairs.iter().copied().collect()
    }

    fn image_items(count: usize) -> Vec<WorkerMediaItem> {
        vec![WorkerMediaItem::new(Modality::Image, "data:image/png;base64,AAAA".to_string()); count]
    }

    /// The settings every pipeline test starts from: a model at `model_dir`
    /// served under its own path, normalized pixels in bfloat16, one-second
    /// fetch timeouts, and no limit, budget or override of any kind; a test
    /// names the fields it is about.
    pub(super) fn pipeline_settings(model_dir: &str) -> WorkerMediaSettings {
        WorkerMediaSettings {
            model_dir: model_dir.to_string(),
            tokenizer_dir: None,
            model_id: model_dir.to_string(),
            served_model_name: None,
            pixel_format: PixelFormat::Normalized,
            encoder_dtype: "bfloat16".to_string(),
            processor_kwargs: serde_json::Map::new(),
            max_items: None,
            engine_item_limits: HashMap::new(),
            max_item_bytes: None,
            allowed_domains: None,
            fetch_timeout: Duration::from_secs(1),
            video_fetch_timeout: Duration::from_secs(1),
            fetch_retry: MediaFetchRetryConfig::default(),
            video_frame_budget: None,
            video_loader_rule: None,
            encoder_budget: None,
            turbojpeg: None,
        }
    }

    /// The engine's `--limit-mm-per-prompt` caps the pipeline's own limits
    /// (`--mm-max-items`, the environment override, the spec's), which keep
    /// their precedence below it; without an engine limit nothing changes.
    #[test]
    fn engine_limits_cap_the_pipelines_own_limits() {
        use ItemLimitSource::{Engine, Env, Flag, Spec};
        let spec = limits(&[(Modality::Image, 128), (Modality::Video, 8)]);
        let at = |limit, source| ItemLimit { limit, source };

        let engine = limits(&[(Modality::Image, 1), (Modality::Video, 2)]);
        let effective = effective_item_limits(&spec, &engine, None, |_| None);
        assert_eq!(effective[&Modality::Image], at(1, Engine));
        assert_eq!(effective[&Modality::Video], at(2, Engine));

        let engine = limits(&[(Modality::Image, 8)]);
        let effective = effective_item_limits(&spec, &engine, Some(3), |_| None);
        assert_eq!(effective[&Modality::Image], at(3, Flag));
        assert_eq!(effective[&Modality::Video], at(3, Flag));
        let effective = effective_item_limits(&spec, &engine, Some(16), |_| None);
        assert_eq!(effective[&Modality::Image], at(8, Engine));
        assert_eq!(effective[&Modality::Video], at(16, Flag));

        let env = |modality| (modality == Modality::Image).then_some(5);
        let effective = effective_item_limits(&spec, &engine, None, env);
        assert_eq!(effective[&Modality::Image], at(5, Env));
        assert_eq!(effective[&Modality::Video], at(8, Spec));
        let effective = effective_item_limits(&spec, &limits(&[(Modality::Image, 4)]), None, env);
        assert_eq!(effective[&Modality::Image], at(4, Engine));

        let effective = effective_item_limits(&spec, &HashMap::new(), None, |_| None);
        assert_eq!(effective[&Modality::Image], at(128, Spec));
        assert_eq!(effective[&Modality::Video], at(8, Spec));
    }

    /// The assembly's refusal of normalized floats by a worker that
    /// normalizes on device is the request's error (a 400 through the
    /// servicer), as on the router-side pipeline; any other assembly error
    /// stays this worker's own.
    #[test]
    fn the_float_refusal_is_the_requests_error_and_other_assembly_errors_ours() {
        let refusal = anyhow::Error::new(FloatsForDeviceNormalization).context("assembly");
        let error = classify_assembly(refusal);
        assert!(matches!(error, WorkerMediaError::Invalid(_)), "{error}");
        assert!(
            error.to_string().contains("mm_device_do_normalize"),
            "{error}"
        );
        let other = classify_assembly(anyhow::anyhow!(
            "multimodal intermediate is missing its first batch"
        ));
        assert!(matches!(other, WorkerMediaError::Internal(_)), "{other}");
    }

    #[test]
    fn over_limit_requests_are_refused_naming_the_limit() {
        let limits = HashMap::from([(
            Modality::Image,
            ItemLimit {
                limit: 1,
                source: ItemLimitSource::Engine,
            },
        )]);
        let error = check_item_counts(&image_items(9), &limits).unwrap_err();
        assert!(matches!(error, WorkerMediaError::Invalid(_)));
        let message = error.to_string();
        assert!(
            message.contains("9 image items")
                && message.contains("limit of 1")
                && message.contains("--limit-mm-per-prompt"),
            "{message}"
        );
        assert!(check_item_counts(&image_items(1), &limits).is_ok());
        // A modality without a limit here is the spec's to validate.
        let videos =
            vec![
                WorkerMediaItem::new(Modality::Video, "data:video/mp4;base64,AAAA".to_string());
                3
            ];
        assert!(check_item_counts(&videos, &limits).is_ok());
    }

    /// End to end on a pipeline: nine images against an engine limit of one
    /// are refused before any fetch, with the limit in the message; one image
    /// goes on into the pipeline.
    #[tokio::test]
    async fn pipeline_refuses_more_images_than_the_engine_takes() {
        let dir = std::env::temp_dir().join(format!(
            "smg-worker-media-engine-limits-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("config.json");
        std::fs::write(
            &config,
            r#"{"model_type": "llava", "image_token_index": 32000}"#,
        )
        .unwrap();
        let settings = WorkerMediaSettings {
            encoder_dtype: "float32".to_string(),
            engine_item_limits: limits(&[(Modality::Image, 1)]),
            encoder_budget: Some(192_000),
            ..pipeline_settings(&dir.display().to_string())
        };
        let pipeline = WorkerMediaPipeline::new(settings, Arc::new(MockTokenizer::new()))
            .await
            .unwrap();
        assert_eq!(
            pipeline.item_limits_summary(),
            "image=1 (the engine's --limit-mm-per-prompt)"
        );
        // The engine's encoder budget reaches the pipeline as given.
        assert_eq!(pipeline.encoder_budget(), Some(192_000));

        let error = pipeline
            .process(vec![1, 2, 3], image_items(9), false)
            .await
            .unwrap_err();
        assert!(
            matches!(
                &error,
                WorkerMediaError::Invalid(message)
                    if message.contains("9 image items") && message.contains("limit of 1")
            ),
            "{error}"
        );
        // Within the limit the request reaches the pipeline proper (which the
        // mock tokenizer, lacking the placeholder token, then refuses).
        let error = pipeline
            .process(vec![1, 2, 3], image_items(1), false)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains("limit of"), "{error}");
        std::fs::remove_file(config).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    /// End to end on a pipeline, against the engine's encoder budget: an
    /// image the llava processor turns into 576 feature tokens is refused
    /// against a budget of 575, one token under it, with both numbers in the
    /// message, and admitted through the whole pipeline against a budget of
    /// 576, exactly at it (the admitted path is the one it was).
    #[tokio::test]
    async fn pipeline_refuses_an_item_above_the_engines_encoder_budget() {
        const PIXEL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        // The processor registry resolves the family from the model id.
        let dir = tempfile::Builder::new()
            .prefix("llava-1.5-")
            .tempdir()
            .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "llava", "image_token_index": 32000}"#,
        )
        .unwrap();
        let path = dir.path().to_str().unwrap().to_string();
        let settings = |encoder_budget| WorkerMediaSettings {
            encoder_dtype: "float32".to_string(),
            encoder_budget,
            ..pipeline_settings(&path)
        };
        let tokenizer = || Arc::new(MockTokenizer::new().with_tokens(&[("<image>", 32000)]));
        let items = [WorkerMediaItem::new(Modality::Image, PIXEL.to_string())];

        let pipeline = WorkerMediaPipeline::new(settings(Some(575)), tokenizer())
            .await
            .unwrap();
        let error = pipeline
            .process(vec![1, 32000, 2], items.to_vec(), false)
            .await
            .unwrap_err();
        assert!(
            matches!(
                &error,
                WorkerMediaError::Invalid(message)
                    if message.contains("image item 1 of 1 is 576 feature tokens")
                        && message.contains("575-token encoder budget")
            ),
            "{error}"
        );

        let pipeline = WorkerMediaPipeline::new(settings(Some(576)), tokenizer())
            .await
            .unwrap();
        let output = pipeline
            .process(vec![1, 32000, 2], items.to_vec(), false)
            .await
            .unwrap();
        assert_eq!(output.prompt_token_ids.len(), 2 + 576);
        assert_eq!(
            output
                .prompt_token_ids
                .iter()
                .filter(|&&id| id == 32000)
                .count(),
            576
        );
        assert_eq!(output.batches.len(), 1);
        let (tokens, sglang, _) = pipeline
            .process_sglang(vec![1, 32000, 2], items.to_vec())
            .await
            .unwrap();
        assert_eq!(tokens, output.prompt_token_ids);
        assert_eq!(sglang.modalities, ["image"]);
        assert_eq!(sglang.im_token_id, Some(32000));
        assert!(
            sglang.image_data.is_empty(),
            "do not duplicate source media beside tensors"
        );
        assert_eq!(
            sglang.mm_placeholders,
            [sglang::PlaceholderRange {
                offset: 1,
                length: 576
            }]
        );
        assert_eq!(
            sglang.pixel_values.as_ref().unwrap().shape,
            output.batches[0].pixel_values.as_ref().unwrap().shape
        );
        // PIXEL stores half-transparent blue. SGLang drops alpha, so its
        // tensor must equal opaque blue, while vLLM composites it over white.
        let mut opaque = items.to_vec();
        opaque[0].url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC".into();
        let (_, opaque_sglang, _) = pipeline
            .process_sglang(vec![1, 32000, 2], opaque.clone())
            .await
            .unwrap();
        let pixels = &sglang.pixel_values.as_ref().unwrap().data;
        assert_eq!(pixels, &opaque_sglang.pixel_values.unwrap().data);
        let Some(vllm::tensor_data::Payload::Inline(vllm_pixels)) =
            &output.batches[0].pixel_values.as_ref().unwrap().payload
        else {
            panic!("expected inline image tensor")
        };
        assert_ne!(pixels, vllm_pixels);
    }

    /// Build an isolated processor registry with explicit model tokens.
    async fn vision_test_pipeline(
        config: &str,
        tokens: &[(&str, u32)],
    ) -> (tempfile::TempDir, WorkerMediaPipeline) {
        let dir = tempfile::Builder::new()
            .prefix("vision-pipeline-")
            .tempdir()
            .unwrap();
        std::fs::write(dir.path().join("config.json"), config).unwrap();
        let path = dir.path().to_str().unwrap().to_string();
        let settings = WorkerMediaSettings {
            model_dir: path.clone(),
            tokenizer_dir: None,
            model_id: path,
            served_model_name: None,
            pixel_format: PixelFormat::Normalized,
            encoder_dtype: "float32".into(),
            processor_kwargs: serde_json::Map::new(),
            max_items: None,
            engine_item_limits: HashMap::new(),
            max_item_bytes: None,
            allowed_domains: None,
            fetch_timeout: Duration::from_secs(1),
            video_fetch_timeout: Duration::from_secs(1),
            fetch_retry: MediaFetchRetryConfig::default(),
            video_frame_budget: None,
            video_loader_rule: None,
            encoder_budget: None,
            turbojpeg: None,
        };
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(tokens));
        let pipeline = WorkerMediaPipeline::new(settings, tokenizer).await.unwrap();
        (dir, pipeline)
    }

    /// The GLM pipeline the video tests share: the family's image tokens, its
    /// video token and the pieces of a frame timestamp.
    async fn glm_video_test_pipeline() -> (tempfile::TempDir, WorkerMediaPipeline) {
        vision_test_pipeline(
            r#"{"model_type":"glm53_flash","image_token_id":32000}"#,
            &[
                ("<|image|>", 32000),
                ("<|begin_of_image|>", 32001),
                ("<|end_of_image|>", 32002),
                ("<|video|>", 32003),
                ("0.0", 32004),
                ("seconds", 32005),
            ],
        )
        .await
    }

    #[tokio::test]
    async fn managed_encoder_rejects_an_image_without_a_size_plan() {
        let (_dir, pipeline) = vision_test_pipeline(
            r#"{"model_type":"llava","image_token_index":32000}"#,
            &[("<image>", 32000)],
        )
        .await;
        let result = pipeline
            .process_sglang_encoder_compact(vec![blank_png_item()], 32 * 1024 * 1024, 1, |_| Ok(()))
            .await;

        assert!(matches!(result, Err(WorkerMediaError::Invalid(message))
            if message.contains("cannot plan llava image pixels")));
    }

    #[tokio::test]
    async fn managed_encoder_preserves_qwen_image_size_refusal() {
        let (_dir, pipeline) = vision_test_pipeline(
            r#"{"model_type":"qwen3_vl","image_token_id":32000,"vision_config":{"patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2}}"#,
            &[("<|image_pad|>", 32000)],
        )
        .await;
        let result = pipeline
            .process_sglang_encoder_compact(
                vec![blank_png_item_with_size(300, 1)],
                32 * 1024 * 1024,
                1,
                |_| Ok(()),
            )
            .await;

        assert!(matches!(result, Err(WorkerMediaError::Media {
            fault: WorkerMediaFault::Client,
            code: MediaErrorCode::InvalidRequest,
            message,
        }) if message.contains("aspect ratio < 200:1")));
    }

    /// A blank 56x56 PNG as an image item.
    fn blank_png_item() -> WorkerMediaItem {
        blank_png_item_with_size(56, 56)
    }

    fn blank_png_item_with_size(width: u32, height: u32) -> WorkerMediaItem {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::new(width, height))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        WorkerMediaItem::new(
            Modality::Image,
            format!(
                "data:image/png;base64,{}",
                STANDARD.encode(png.into_inner())
            ),
        )
    }

    /// The one-second test clip as a video item.
    fn testsrc_video_item() -> WorkerMediaItem {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let video = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../crates/multimodal/tests/fixtures/videos/testsrc_128x96_8fps_1s.mp4"
        ));
        WorkerMediaItem::new(
            Modality::Video,
            format!("data:video/mp4;base64,{}", STANDARD.encode(video)),
        )
    }

    #[tokio::test]
    /// Compare BF16 pixels with an independent nearest-even reference and unchanged metadata.
    async fn sglang_worker_bfloat16_rounds_once_and_preserves_metadata() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let (_dir, mut pipeline) = vision_test_pipeline(
            r#"{"model_type":"glm53_flash","image_token_id":32000}"#,
            &[
                ("<|image|>", 32000),
                ("<|begin_of_image|>", 32001),
                ("<|end_of_image|>", 32002),
            ],
        )
        .await;
        let image = image::RgbImage::from_fn(56, 56, |x, y| {
            image::Rgb([(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8])
        });
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let items = [WorkerMediaItem::new(
            Modality::Image,
            format!(
                "data:image/png;base64,{}",
                STANDARD.encode(bytes.into_inner())
            ),
        )];
        let (float_tokens, float, _) = pipeline
            .process_sglang(vec![1, 32000, 2], items.to_vec())
            .await
            .unwrap();
        pipeline.assembly.encoder_dtype = "bfloat16".into();
        let (bf_tokens, bf, _) = pipeline
            .process_sglang(vec![1, 32000, 2], items.to_vec())
            .await
            .unwrap();
        assert_eq!(float_tokens, bf_tokens);
        assert_eq!(float.model_specific_tensors, bf.model_specific_tensors);
        assert_eq!(float.mm_placeholders, bf.mm_placeholders);
        let float = float.pixel_values.unwrap();
        let bf = bf.pixel_values.unwrap();
        assert_eq!(float.dtype, "float32");
        assert_eq!(bf.dtype, "bfloat16");
        assert_eq!(float.shape, bf.shape);
        assert_eq!(float.data.len(), bf.data.len() * 2);
        // Independent IEEE round-to-nearest-even reference for these finite values.
        for (source, actual) in float
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .zip(bf.data.as_chunks::<2>().0)
        {
            let bits = u32::from_le_bytes(*source);
            let expected = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
            assert_eq!(u16::from_le_bytes(*actual), expected);
        }
        pipeline.assembly.encoder_dtype = "int8".into();
        assert!(pipeline
            .process_sglang(vec![1, 32000, 2], items.to_vec())
            .await
            .unwrap_err()
            .to_string()
            .contains("media dtype"));
    }

    /// The identity a worker-side prefill returns to its decode side is the
    /// batch through the shared pixel-less rule: the expanded prompt, no
    /// pixels, the inline grid alone of the tensors, the hashes and the
    /// placeholders as sent. A caller that wants no identity gets none.
    #[tokio::test]
    async fn the_worker_side_identity_is_the_batch_without_its_pixels() {
        let (_dir, pipeline) = vision_test_pipeline(
            r#"{"model_type":"glm53_flash","image_token_id":32000}"#,
            &[
                ("<|image|>", 32000),
                ("<|begin_of_image|>", 32001),
                ("<|end_of_image|>", 32002),
            ],
        )
        .await;
        let items = [blank_png_item()];
        let output = pipeline
            .process(vec![1, 32000, 2], items.to_vec(), true)
            .await
            .unwrap();
        let batch = &output.batches[0];
        assert!(batch.pixel_values.is_some());
        assert!(!batch.mm_hashes.is_empty());
        assert!(batch.model_specific_tensors.contains_key("image_grid_thw"));
        let identity = output
            .identity
            .as_ref()
            .expect("the identity the caller wanted");
        assert_eq!(identity.prompt_token_ids, output.prompt_token_ids);
        assert!(identity.extra_mm_inputs.is_empty());
        let stripped = identity.mm_inputs.as_ref().expect("the batch's identity");
        assert!(
            stripped.pixel_values.is_none(),
            "the identity carries no pixels"
        );
        let kept: Vec<&String> = stripped.model_specific_tensors.keys().collect();
        assert_eq!(kept, ["image_grid_thw"], "the inline grid alone rides");
        assert_eq!(stripped.mm_hashes, batch.mm_hashes);
        assert_eq!(stripped.mm_placeholders, batch.mm_placeholders);
        assert_eq!(stripped.im_token_id, batch.im_token_id);
        assert_eq!(stripped.batched_keys, ["image_grid_thw"]);
        assert_eq!(stripped.keep_on_cpu_keys, ["image_grid_thw"]);
        // This family lays its pixels out flat: they are named in `flat_keys`
        // with their sizes tensor, never in `batched_keys`, and the identity
        // drops the entry with the pixels.
        assert!(batch.flat_keys.contains_key("pixel_values"));
        assert!(stripped.flat_keys.is_empty());

        let output = pipeline
            .process(vec![1, 32000, 2], items.to_vec(), false)
            .await
            .unwrap();
        assert!(output.identity.is_none());
    }

    /// Grouped references retain per-modality anchors in interleaved prompts.
    /// Runs where ffmpeg and ffprobe are installed, skips elsewhere.
    #[tokio::test]
    async fn sglang_mixed_media_preserves_interleaved_anchors() {
        if !video_tools_available() {
            return;
        }
        let (_dir, pipeline) = glm_video_test_pipeline().await;
        // Match the reference adapter: URLs grouped by modality, while the
        // actual prompt interleaves media in either order.
        let image = blank_png_item();
        let video = testsrc_video_item();
        for prompt in [
            vec![1, 32000, 2, 32003, 2, 32000, 2],
            vec![1, 32003, 2, 32000, 2, 32000, 2],
        ] {
            let video_first = prompt[1] == 32003;
            let items = [image.clone(), image.clone(), video.clone()];
            let (tokens, mm, extras) = pipeline
                .process_sglang(prompt.clone(), items.to_vec())
                .await
                .unwrap();
            let expected = pipeline
                .process_inputs(prompt, items.to_vec(), RuntimeType::Sglang, None)
                .await
                .unwrap();
            assert_eq!(tokens, expected.expanded_token_ids);
            assert_eq!(extras.len(), 1);
            let batches: Vec<_> = std::iter::once(&mm).chain(&extras).collect();
            let images = batches.iter().find(|b| b.modalities == ["image"]).unwrap();
            let videos = batches.iter().find(|b| b.modalities == ["video"]).unwrap();
            assert_eq!(images.mm_placeholders.len(), 2);
            assert!(images.model_specific_tensors.contains_key("image_grid_thw"));
            assert!(videos.model_specific_tensors.contains_key("video_grid_thw"));
            let mut spans = Vec::new();
            for batch in batches {
                assert!(batch.pixel_values.is_some());
                for p in &batch.mm_placeholders {
                    let start = p.offset as usize;
                    let end = start + p.length as usize;
                    assert!(tokens[start..end]
                        .iter()
                        .all(|&t| Some(t) == batch.im_token_id));
                    spans.push((start, end, batch.modalities[0].as_str()));
                }
            }
            spans.sort_unstable();
            assert!(spans.windows(2).all(|pair| pair[0].1 <= pair[1].0));
            let mut order = spans.iter().map(|span| span.2).collect::<Vec<_>>();
            order.dedup();
            assert_eq!(
                order,
                if video_first {
                    vec!["video", "image"]
                } else {
                    vec!["image", "video", "image"]
                }
            );
            assert!(!tokens.contains(&32003), "all video anchors must expand");
        }
    }

    /// Check real video sampling, timestamps and temporal patch offsets across engines.
    /// Runs where ffmpeg and ffprobe are installed, skips elsewhere.
    #[tokio::test]
    async fn sglang_glm_video_preserves_tensors_and_temporal_patch_offsets() {
        if !video_tools_available() {
            return;
        }
        let (_dir, pipeline) = glm_video_test_pipeline().await;
        let items = [testsrc_video_item()];
        let (tokens, sglang, _) = pipeline
            .process_sglang(vec![1, 32003, 2], items.to_vec())
            .await
            .unwrap();
        let vllm = pipeline
            .process(vec![1, 32003, 2], items.to_vec(), false)
            .await
            .unwrap();
        assert_eq!(tokens, vllm.prompt_token_ids);
        assert_eq!(sglang.modalities, ["video"]);
        assert_eq!(sglang.im_token_id, Some(32000));
        assert!(!tokens.contains(&32003));
        assert!(
            tokens.windows(2).any(|pair| pair == [32004, 32005]),
            "keep the frame timestamp after its vision group"
        );
        assert!(sglang.video_data.is_empty());
        let grid = &sglang.model_specific_tensors["video_grid_thw"];
        let dims: Vec<i64> = grid
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect();
        let expected = (dims[0] * dims[1] * dims[2] / 4) as u32;
        assert_eq!(
            sglang.mm_placeholders.iter().map(|p| p.length).sum::<u32>(),
            expected
        );
        assert_eq!(sglang.mm_placeholders.len(), dims[0] as usize);
        for p in &sglang.mm_placeholders {
            assert!(tokens[p.offset as usize..(p.offset + p.length) as usize]
                .iter()
                .all(|&t| t == 32000));
        }
        let Some(vllm::tensor_data::Payload::Inline(pixels)) = vllm.batches[0]
            .pixel_values
            .as_ref()
            .unwrap()
            .payload
            .as_ref()
        else {
            panic!("worker pipeline must return inline tensors")
        };
        assert_eq!(&sglang.pixel_values.as_ref().unwrap().data, pixels);
    }

    /// The identity of a request spanning two modalities strips its extra
    /// batch by the same rule as the first: the video batch rides without
    /// its pixels, with its inline grid tensors alone, and with its hashes
    /// and placeholders as sent. Runs where ffmpeg and ffprobe are
    /// installed, skips elsewhere.
    #[tokio::test]
    async fn the_worker_side_identity_strips_the_extra_batch_too() {
        if !video_tools_available() {
            return;
        }
        let (_dir, pipeline) = glm_video_test_pipeline().await;
        let items = [blank_png_item(), testsrc_video_item()];
        let output = pipeline
            .process(vec![1, 32000, 2, 32003, 2], items.to_vec(), true)
            .await
            .unwrap();
        assert_eq!(output.batches.len(), 2, "one batch per modality");
        let video_batch = output
            .batches
            .iter()
            .find(|batch| batch.model_specific_tensors.contains_key("video_grid_thw"))
            .expect("the video's batch");
        assert!(video_batch.pixel_values.is_some());
        assert!(!video_batch.mm_hashes.is_empty());
        let identity = output
            .identity
            .as_ref()
            .expect("the identity the caller wanted");
        assert_eq!(identity.prompt_token_ids, output.prompt_token_ids);
        let [extra] = identity.extra_mm_inputs.as_slice() else {
            panic!(
                "one extra batch, the video's, not {}",
                identity.extra_mm_inputs.len()
            );
        };
        assert!(
            extra.pixel_values.is_none(),
            "the extra batch carries no pixels"
        );
        let mut kept: Vec<&String> = extra.model_specific_tensors.keys().collect();
        kept.sort();
        assert_eq!(
            kept,
            ["video_grid_thw", "video_second_per_grid"],
            "the inline grids alone ride"
        );
        assert_eq!(extra.mm_hashes, video_batch.mm_hashes);
        assert_eq!(extra.mm_placeholders, video_batch.mm_placeholders);
        assert_eq!(extra.modality, video_batch.modality);
        assert_eq!(extra.im_token_id, video_batch.im_token_id);
        // The key lists shrink to the tensors that stay: the pixels' entry
        // goes, the two grids keep theirs. Pinned whole: an emptied list
        // passes any check over its members.
        let mut batched: Vec<&String> = extra.batched_keys.iter().collect();
        batched.sort();
        assert_eq!(batched, ["video_grid_thw", "video_second_per_grid"]);
        assert_eq!(extra.keep_on_cpu_keys, ["video_grid_thw"]);
        assert!(extra.flat_keys.is_empty());
        let first = identity
            .mm_inputs
            .as_ref()
            .expect("the first batch's identity");
        assert!(first.pixel_values.is_none());
        assert_eq!(first.mm_hashes, output.batches[0].mm_hashes);
        assert_eq!(first.batched_keys, ["image_grid_thw"]);
        assert_eq!(first.keep_on_cpu_keys, ["image_grid_thw"]);
        assert!(first.flat_keys.is_empty());
    }

    /// Only GLM with both tokenizer files can advertise the pixel-less contract.
    #[tokio::test]
    async fn sglang_reuse_requires_supported_processor_and_complete_fingerprint() {
        for model_type in ["glm53_flash", "llava", "deepseek_v41"] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::json!({"model_type": model_type, "image_token_id": 32000,
                    "image_token_index": 32000})
                .to_string(),
            )
            .unwrap();
            let path = dir.path().to_str().unwrap();
            for complete in [false, true] {
                if complete {
                    for name in ["tokenizer.json", "tokenizer_config.json"] {
                        std::fs::write(dir.path().join(name), "{}").unwrap();
                    }
                }
                let pipeline = WorkerMediaPipeline::new(
                    pipeline_settings(path),
                    Arc::new(MockTokenizer::new()),
                )
                .await
                .unwrap();
                assert!(pipeline.components.drain_fetches_on_error);
                assert_eq!(
                    pipeline.sglang_identity_key().is_some(),
                    model_type == "glm53_flash" && complete,
                    "{model_type}: {complete}"
                );
            }
        }
    }

    /// Reuse follows the tokenizer actually loaded, including a separate local directory.
    #[tokio::test]
    async fn sglang_fingerprint_uses_resolved_tokenizer_directory() {
        let model = tempfile::tempdir().unwrap();
        let tokenizer = tempfile::tempdir().unwrap();
        std::fs::write(
            model.path().join("config.json"),
            r#"{"model_type":"glm53_flash"}"#,
        )
        .unwrap();
        let mut settings = pipeline_settings(model.path().to_str().unwrap());
        settings.tokenizer_dir = Some(tokenizer.path().to_str().unwrap().to_owned());
        for name in ["tokenizer.json", "tokenizer_config.json"] {
            std::fs::write(tokenizer.path().join(name), "{}").unwrap();
        }
        let first = WorkerMediaPipeline::new(settings.clone(), Arc::new(MockTokenizer::new()))
            .await
            .unwrap();
        assert!(first.sglang_identity_key().is_some());
        std::fs::write(
            tokenizer.path().join("tokenizer_config.json"),
            r#"{"changed":true}"#,
        )
        .unwrap();
        let changed = WorkerMediaPipeline::new(settings.clone(), Arc::new(MockTokenizer::new()))
            .await
            .unwrap();
        assert_ne!(first.sglang_identity_key(), changed.sglang_identity_key());
        std::fs::remove_file(tokenizer.path().join("tokenizer.json")).unwrap();
        let missing = WorkerMediaPipeline::new(settings, Arc::new(MockTokenizer::new()))
            .await
            .unwrap();
        assert!(missing.sglang_identity_key().is_none());
    }

    /// The Rust servicer runs the router's source policy, preserves the resulting
    /// patch grid through preprocessing and emits exactly that many image tokens.
    #[tokio::test]
    async fn minimax_worker_resizes_once_from_source_geometry() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let dir = tempfile::Builder::new()
            .prefix("minimax-m3-")
            .tempdir()
            .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"minimax_m3_vl","image_token_index":32000}"#,
        )
        .unwrap();
        let path = dir.path().to_str().unwrap();
        let settings = WorkerMediaSettings {
            encoder_dtype: "float32".into(),
            ..pipeline_settings(path)
        };
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(&[
            ("]<]image[>[", 32000),
            ("]<]start of image[>[", 32001),
            ("]<]end of image[>[", 32002),
        ]));
        let pipeline = WorkerMediaPipeline::new(settings, tokenizer).await.unwrap();
        for (width, height, tokens, router_tokens) in [
            (1000, 1000, 1296, 1225),
            (2200, 100, 288, 70),
            (1000, 50, 288, 70),
            (224, 112, 72, 72),
        ] {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(width, height)
                .write_to(&mut bytes, image::ImageFormat::Png)
                .unwrap();
            let item = WorkerMediaItem::new(
                Modality::Image,
                format!(
                    "data:image/png;base64,{}",
                    STANDARD.encode(bytes.into_inner())
                ),
            );
            let output = pipeline
                .process(vec![1, 32000, 2], vec![item.clone()], false)
                .await
                .unwrap();
            assert_eq!(
                output
                    .prompt_token_ids
                    .iter()
                    .filter(|&&id| id == 32000)
                    .count(),
                tokens
            );
            assert_eq!(
                output.batches[0].pixel_values.as_ref().unwrap().shape,
                vec![(tokens * 4) as u32, 1176]
            );
            // The same cap on the worker's own item is applied as the router
            // applies it below.
            let hinted = WorkerMediaItem {
                hints: MediaItemHints {
                    max_long_side_pixel: Some(1000),
                    fps: None,
                    detail: None,
                },
                ..item.clone()
            };
            let worker_side = pipeline
                .process(vec![1, 32000, 2], vec![hinted], false)
                .await
                .unwrap();
            assert_eq!(
                worker_side
                    .prompt_token_ids
                    .iter()
                    .filter(|&&id| id == 32000)
                    .count(),
                router_tokens,
                "{width}x{height}: the worker applies the item's cap"
            );
            // The router also accepts a non-grid request cap, before handing
            // the aligned dimensions to the same cached image processor, and
            // reads the same in front of SGLang pools: no loader stands ahead
            // of its pipeline.
            for runtime in [None, Some(RuntimeType::Sglang)] {
                let plan = MediaPlan::new(vec![MediaContentPart::ImageUrl {
                    url: item.url.clone().into(),
                    detail: None,
                    uuid: None,
                    max_long_side_pixel: Some(1000),
                }]);
                let routed = super::super::process::process_multimodal_plan(
                    plan,
                    &pipeline.model_id,
                    pipeline.tokenizer.as_ref(),
                    vec![1, 32000, 2],
                    &pipeline.components,
                    CONFIG_KEY,
                    &pipeline.model_dir,
                    pipeline.assembly.image_wire_dtype(),
                    None,
                    llm_multimodal::TransparencyPolicy::CompositeOverWhite,
                    runtime,
                    None,
                )
                .await
                .unwrap();
                assert_eq!(
                    routed
                        .expanded_token_ids
                        .iter()
                        .filter(|&&id| id == 32000)
                        .count(),
                    router_tokens,
                    "{runtime:?}"
                );
            }
        }
    }

    /// The inline payload cap sizes a `data:` URL by the shared rule: the
    /// scheme's case does not matter, so an uppercase scheme cannot slip a
    /// payload past `--mm-max-item-bytes` that the router and the servicer
    /// refuse; the refusal names the worker as the flag's owner and is the
    /// request's own media, under the size code.
    #[tokio::test]
    async fn pipeline_caps_an_inline_payload_whatever_the_scheme_case() {
        let dir = std::env::temp_dir().join(format!(
            "smg-worker-media-item-bytes-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("config.json");
        std::fs::write(
            &config,
            r#"{"model_type": "llava", "image_token_index": 32000}"#,
        )
        .unwrap();
        let settings = WorkerMediaSettings {
            encoder_dtype: "float32".to_string(),
            max_item_bytes: Some(4),
            ..pipeline_settings(&dir.display().to_string())
        };
        let pipeline = WorkerMediaPipeline::new(settings, Arc::new(MockTokenizer::new()))
            .await
            .unwrap();

        for url in [
            "data:image/png;base64,AAAAAAAA",
            "DATA:image/png;base64,AAAAAAAA",
        ] {
            let items = [WorkerMediaItem::new(Modality::Image, url.to_string())];
            let error = pipeline
                .process(vec![1, 2, 3], items.to_vec(), false)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    &error,
                    WorkerMediaError::Media {
                        fault: WorkerMediaFault::Client,
                        code: MediaErrorCode::TooLarge,
                        message,
                    } if message.contains("inline payload is 6 bytes")
                        && message.contains("(the worker's --mm-max-item-bytes)")
                ),
                "{url}: {error:?}"
            );
        }
        std::fs::remove_file(config).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    /// The hints of `max_long_side_pixel` and `fps`.
    fn hints(max_long_side_pixel: Option<u32>, fps: Option<f64>) -> MediaItemHints {
        MediaItemHints {
            max_long_side_pixel,
            fps,
            detail: None,
        }
    }

    /// An item's hints become its content part's, as the Router's request
    /// would carry them; a sampling rate on an image is refused before any
    /// fetch, since an image part has none.
    #[tokio::test]
    async fn an_items_hints_become_its_content_parts() {
        let (_dir, pipeline) = glm_video_test_pipeline().await;
        let image = WorkerMediaItem {
            hints: hints(Some(504), None),
            ..WorkerMediaItem::new(Modality::Image, "https://a/1.png".to_string())
        };
        let MediaContentPart::ImageUrl {
            max_long_side_pixel,
            ..
        } = pipeline.part(0, image.clone()).unwrap()
        else {
            panic!("an image item is an image part");
        };
        assert_eq!(max_long_side_pixel, Some(504));
        let video = WorkerMediaItem {
            detail: Some(ImageDetail::High),
            hints: hints(Some(1008), Some(2.0)),
            ..WorkerMediaItem::new(Modality::Video, "https://a/1.mp4".to_string())
        };
        let MediaContentPart::VideoUrl {
            detail,
            max_long_side_pixel,
            fps,
            ..
        } = pipeline.part(1, video).unwrap()
        else {
            panic!("a video item is a video part");
        };
        assert_eq!(
            (detail, max_long_side_pixel, fps),
            (Some(ImageDetail::High), Some(1008), Some(2.0))
        );
        let error = pipeline
            .part(
                2,
                WorkerMediaItem {
                    hints: hints(Some(504), Some(2.0)),
                    ..image
                },
            )
            .unwrap_err();
        assert!(
            matches!(&error, WorkerMediaError::Invalid(message) if message.contains("fps is a video hint")),
            "{error}"
        );
    }

    /// The worker holds an item's hints to the bounds the Router's pipeline
    /// holds them to, as the request's own media fault the Router answers a
    /// 400 `invalid_multimodal_request` for: a video's rate outside 0.2 to
    /// 5 fps, a frame cap outside 150 to 3584 pixels or off the 28-pixel
    /// grid, an image cap off that grid. A process with no video decoder
    /// refuses a video part up front, so the video cases run where ffmpeg
    /// and ffprobe are installed and skip elsewhere; the image case runs on
    /// every host.
    #[tokio::test]
    async fn a_hint_out_of_the_pipelines_bounds_is_the_requests_media_fault() {
        let (_dir, pipeline) = glm_video_test_pipeline().await;
        let videos_decode = video_tools_available();
        let video = |hinted| WorkerMediaItem {
            hints: hinted,
            ..testsrc_video_item()
        };
        let image = |hinted| WorkerMediaItem {
            hints: hinted,
            ..blank_png_item()
        };
        for (name, item, prompt) in [
            ("fps below the range", video(hints(None, Some(0.1))), 32003),
            ("fps above the range", video(hints(None, Some(6.0))), 32003),
            (
                "fps not a number",
                video(hints(None, Some(f64::NAN))),
                32003,
            ),
            (
                "frame cap below the range",
                video(hints(Some(140), None)),
                32003,
            ),
            (
                "frame cap above the range",
                video(hints(Some(3612), None)),
                32003,
            ),
            (
                "frame cap off the grid",
                video(hints(Some(1000), None)),
                32003,
            ),
            (
                "image cap off the grid",
                image(hints(Some(500), None)),
                32000,
            ),
        ] {
            if item.modality == Modality::Video && !videos_decode {
                continue;
            }
            let error = pipeline
                .process(vec![1, prompt, 2], vec![item], false)
                .await
                .expect_err(name);
            assert!(
                matches!(
                    error,
                    WorkerMediaError::Media {
                        fault: WorkerMediaFault::Client,
                        code: MediaErrorCode::InvalidRequest,
                        ..
                    }
                ),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn data_url_payload_size_is_estimated_like_the_python_servicer() {
        // The shared estimator counts base64 padding, as the servicer does.
        assert_eq!(
            data_url_payload_bytes("data:image/png;base64,AAAA"),
            Some(3)
        );
        assert_eq!(
            data_url_payload_bytes("data:image/png;base64,AAA="),
            Some(3)
        );
        assert_eq!(data_url_payload_bytes("DATA:text/plain,hello"), Some(5));
        assert_eq!(data_url_payload_bytes("https://example.com/x.png"), None);
    }

    /// A fetch that ran out of its budget is the media host's fault for now
    /// (a fetch failure to the client); a reference the request got wrong is
    /// the request's own, refused as sent; neither is the worker's; a clip
    /// over the decoded-size cap is
    /// the request's own under the size code; a scratch file that failed on
    /// this side and a decoder this side cannot start are the worker's own,
    /// as is a failure with no connector error in its chain.
    #[test]
    fn fetch_failures_are_classified_by_fault() {
        for error in [
            anyhow::Error::new(MultiModalError::Media(
                MediaConnectorError::InputBudgetExhausted("decode budget".into()),
            )),
            anyhow::Error::new(EncoderPixelBudgetExhausted("artifact budget".into())),
            anyhow::Error::new(TransformError::CpuBudgetExhausted("video budget".into())),
        ] {
            assert!(matches!(
                classify(error.context("managed media preprocessing")),
                WorkerMediaError::ResourceExhausted(_)
            ));
        }
        let timeout = anyhow::Error::new(MultiModalError::Media(MediaConnectorError::Timeout {
            url: "https://media.example/clip.mp4".to_string(),
            budget: Duration::from_secs(1),
        }))
        .context("Failed to finalize multimodal tracker");
        assert!(matches!(
            classify(timeout),
            WorkerMediaError::Media {
                fault: WorkerMediaFault::Transient,
                code: MediaErrorCode::FetchFailed,
                ..
            }
        ));
        let scheme = anyhow::Error::new(MediaConnectorError::UnsupportedScheme("ftp".to_string()));
        assert!(matches!(
            classify(scheme),
            WorkerMediaError::Media {
                fault: WorkerMediaFault::Client,
                code: MediaErrorCode::InvalidRequest,
                ..
            }
        ));
        let over_cap = anyhow::Error::new(MultiModalError::Media(
            MediaConnectorError::DecodedTooLarge {
                media: "video RGB",
                bytes: 2_208_384_000,
                limit: 1_073_741_824,
                knob: "SMG_VIDEO_MAX_DECODED_BYTES",
            },
        ))
        .context("Failed to finalize multimodal tracker");
        assert!(matches!(
            classify(over_cap),
            WorkerMediaError::Media {
                fault: WorkerMediaFault::Client,
                code: MediaErrorCode::TooLarge,
                ..
            }
        ));
        let part = anyhow::Error::new(MultiModalError::UnsupportedContent("image_embeds"));
        assert!(matches!(classify(part), WorkerMediaError::Invalid(_)));
        let scratch = anyhow::Error::new(MultiModalError::Media(MediaConnectorError::DecodeIo(
            std::io::Error::other("no space left on device"),
        )))
        .context("Failed to finalize multimodal tracker");
        assert!(matches!(classify(scratch), WorkerMediaError::Internal(_)));
        let decoder = anyhow::Error::new(MultiModalError::Media(
            MediaConnectorError::decoder_unavailable("ffmpeg executable not found".to_string()),
        ))
        .context("Failed to finalize multimodal tracker");
        assert!(matches!(classify(decoder), WorkerMediaError::Internal(_)));
        let other = anyhow::anyhow!("preprocess failed");
        assert!(matches!(classify(other), WorkerMediaError::Internal(_)));
        // A video part on a worker whose host lacks the video decoder is
        // refused up front as this host's own fault (INTERNAL on the wire),
        // which the router replays on another worker, as the decode's
        // DecoderUnavailable was before the short-circuit.
        let no_decoder = anyhow::Error::new(VideoDecoderUnavailable {
            why: "ffmpeg executable not found; install ffmpeg to decode video_url inputs",
        })
        .context("Failed to process the plan");
        assert!(matches!(
            classify(no_decoder),
            WorkerMediaError::Internal(message) if message.contains("ffmpeg executable not found")
        ));
        // An item above the engine's encoder budget is the caller's, with the
        // item's size and the budget in the message, at any depth of the chain.
        let over_budget = anyhow::Error::new(ItemOverEncoderBudget {
            modality: Modality::Video,
            position: 1,
            count: 1,
            feature_tokens: 192_001,
            sampled_frames: Some(900),
            budget: 192_000,
        })
        .context("Failed to process the plan");
        assert!(matches!(
            classify(over_budget),
            WorkerMediaError::Invalid(message)
                if message.contains("192001 feature tokens (900 sampled frames)")
                    && message.contains("192000-token encoder budget")
        ));
        // A size the processor's rule refuses is the request's media.
        let size = anyhow::Error::new(super::super::process::ImageSizeRefused("thin".into()))
            .context("Failed to process the plan");
        assert!(matches!(
            classify(size),
            WorkerMediaError::Media {
                fault: WorkerMediaFault::Client,
                code: MediaErrorCode::InvalidRequest,
                ..
            }
        ));
        // Client-side preprocessing transform refusals (direct or wrapped in
        // PreprocessingError) stay client media faults; allocator ReserveRefused
        // remains internal, and CpuBudgetExhausted remains resource exhausted.
        for error in [
            anyhow::Error::new(TransformError::EmptyBatch),
            anyhow::Error::new(TransformError::InvalidShape {
                expected: "aspect ratio < 200:1".to_string(),
                actual: vec![4, 1200],
            }),
            anyhow::Error::new(TransformError::InconsistentShapes),
            anyhow::Error::new(super::super::process::PreprocessingError::new(
                "Video preprocessing failed",
                TransformError::ShapeError("video frames must have identical dimensions".into()),
            )),
        ] {
            assert!(matches!(
                classify(error),
                WorkerMediaError::Media {
                    fault: WorkerMediaFault::Client,
                    code: MediaErrorCode::InvalidRequest,
                    ..
                }
            ));
        }
        let decoded_audio_too_large =
            anyhow::Error::new(super::super::process::PreprocessingError::new(
                "Audio preprocessing failed",
                TransformError::DecodedTooLarge {
                    stage: "decoded",
                    bytes: 16,
                    limit: 8,
                    knob: "SMG_AUDIO_MAX_DECODED_BYTES",
                },
            ));
        assert!(matches!(
            classify(decoded_audio_too_large),
            WorkerMediaError::Media {
                fault: WorkerMediaFault::Client,
                code: MediaErrorCode::TooLarge,
                ..
            }
        ));
        let reserve_refused = anyhow::Error::new(super::super::process::PreprocessingError::new(
            "Video preprocessing failed",
            TransformError::ReserveRefused("no room".into()),
        ));
        assert!(matches!(
            classify(reserve_refused),
            WorkerMediaError::Internal(_)
        ));
        let cpu_budget = anyhow::Error::new(super::super::process::PreprocessingError::new(
            "Video preprocessing failed",
            TransformError::CpuBudgetExhausted("cpu memory budget exhausted".into()),
        ));
        assert!(matches!(
            classify(cpu_budget),
            WorkerMediaError::ResourceExhausted(_)
        ));
    }
    /// SGLang follows its day-0 source geometry and advertises pixel-less Decode reuse.
    #[tokio::test]
    async fn sglang_minimax_matches_day0_image_geometry_and_reuse_contract() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"minimax_m3_vl","image_token_index":32000}"#,
        )
        .unwrap();
        for name in ["tokenizer.json", "tokenizer_config.json"] {
            std::fs::write(dir.path().join(name), "{}").unwrap();
        }
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(&[
            ("]<]image[>[", 32000),
            ("]<]start of image[>[", 32001),
            ("]<]end of image[>[", 32002),
        ]));
        let settings = pipeline_settings(dir.path().to_str().unwrap());
        // The same checkpoint must keep the pre-existing vLLM defaults. Native
        // source-policy overrides belong only to the explicit SGLang constructor.
        let vllm = WorkerMediaPipeline::new(settings.clone(), tokenizer.clone())
            .await
            .unwrap();
        assert!(vllm.sglang_identity_key().is_none());
        let vllm_config = vllm
            .components
            .config_registry
            .get_or_load(CONFIG_KEY, dir.path().to_str().unwrap())
            .await
            .unwrap();
        assert!(!vllm_config
            .preprocessor_config
            .get_extra::<bool>(llm_multimodal::minimax_resize::SGLANG_RESIZE_KEY)
            .unwrap_or(false));
        assert!(vllm_config.video_preprocessor_config.is_none());
        let pipeline = WorkerMediaPipeline::new_sglang(settings, tokenizer)
            .await
            .unwrap();
        assert!(pipeline.sglang_identity_key().is_some());
        let loaded = pipeline
            .components
            .config_registry
            .get_or_load(CONFIG_KEY, dir.path().to_str().unwrap())
            .await
            .unwrap();
        assert_eq!(
            loaded.video_preprocessor_config.as_ref().unwrap().do_resize,
            Some(false)
        );
        // The family's entry stamps a video only where its config carries the mark.
        assert_eq!(
            loaded
                .video_preprocessor_config
                .as_ref()
                .unwrap()
                .get_extra::<bool>(llm_multimodal::minimax_resize::SGLANG_RESIZE_KEY),
            Some(true)
        );
        // Independent day-0 source resize: 112², 504², 1036², and 2016x112.
        for (width, height, tokens) in [
            (56, 56, 16),
            (512, 512, 324),
            (1024, 1024, 1369),
            (1000, 50, 288),
        ] {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(width, height)
                .write_to(&mut bytes, image::ImageFormat::Png)
                .unwrap();
            let item = WorkerMediaItem::new(
                Modality::Image,
                format!(
                    "data:image/png;base64,{}",
                    STANDARD.encode(bytes.into_inner())
                ),
            );
            let (ids, mm, _) = pipeline
                .process_sglang(vec![1, 32000, 2], vec![item])
                .await
                .unwrap();
            assert_eq!(ids.iter().filter(|&&id| id == 32000).count(), tokens);
            assert_eq!(
                mm.pixel_values.as_ref().unwrap().shape,
                [(tokens * 4) as u32, 1176]
            );
            assert_eq!(mm.pixel_values.as_ref().unwrap().dtype, "bfloat16");
            assert_eq!(mm.mm_placeholders.len(), 1);
            assert_eq!(mm.mm_placeholders[0].offset, 2);
            assert_eq!(mm.mm_placeholders[0].length, tokens as u32);
            assert_eq!(ids[1], 32001);
            assert_eq!(ids[ids.len() - 2], 32002);
        }
    }

    /// Managed SGLang encoder compact preprocessing honors `WorkerMediaItem.detail`
    /// (`low` = 672, `auto` = 2016, `high` = 3584) on MiniMax-M3 images and keeps
    /// distinct item hashes per tier.
    #[tokio::test]
    async fn sglang_minimax_encoder_compact_applies_image_detail_tiers() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"minimax_m3_vl","image_token_index":32000}"#,
        )
        .unwrap();
        for name in ["tokenizer.json", "tokenizer_config.json"] {
            std::fs::write(dir.path().join(name), "{}").unwrap();
        }
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(&[
            ("]<]image[>[", 32000),
            ("]<]start of image[>[", 32001),
            ("]<]end of image[>[", 32002),
        ]));
        let pipeline = WorkerMediaPipeline::new_sglang(
            pipeline_settings(dir.path().to_str().unwrap()),
            tokenizer,
        )
        .await
        .unwrap();

        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(4000, 2000)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let url = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(bytes.into_inner())
        );

        let mut item_hashes = Vec::new();
        for (detail, expected_grid, expected_tokens) in [
            (Some(ImageDetail::Low), [1, 24, 48], 288u32),
            (Some(ImageDetail::Auto), [1, 72, 144], 2592u32),
            (Some(ImageDetail::High), [1, 128, 256], 8192u32),
        ] {
            let item = WorkerMediaItem {
                detail,
                ..WorkerMediaItem::new(Modality::Image, url.clone())
            };
            let (compact, _) = pipeline
                .process_sglang_encoder_compact(vec![item], 128 * 1024 * 1024, 1, |_| Ok(()))
                .await
                .unwrap();
            assert_eq!(compact.batches.len(), 1);
            let batch = &compact.batches[0];
            assert_eq!(batch.grid_thw, vec![expected_grid], "detail={detail:?}");
            assert_eq!(
                batch.placeholder_lengths,
                vec![expected_tokens],
                "detail={detail:?}"
            );
            item_hashes.push(batch.item_hashes[0].clone());
        }
        assert_ne!(item_hashes[0], item_hashes[1]);
        assert_ne!(item_hashes[1], item_hashes[2]);
    }

    /// A Step3-VL checkpoint on an SGLang worker takes SGLang's crop window
    /// boundary, on a vLLM worker vLLM's: a 728 x 728 image expands to the
    /// view alone (169 image tokens, 171 in its layout) on the one, and to the
    /// view and four crops (493, 504) on the other.
    #[tokio::test]
    async fn step3_vl_takes_the_crop_window_boundary_of_the_workers_engine() {
        let (dir, tokenizer, url) = step3_checkpoint("step3_vl");
        let settings = pipeline_settings(dir.path().to_str().unwrap());
        let item = WorkerMediaItem::new(Modality::Image, url);
        let vllm = WorkerMediaPipeline::new(settings.clone(), tokenizer.clone())
            .await
            .unwrap()
            .process(vec![1, 128001, 2], vec![item.clone()], false)
            .await
            .unwrap();
        assert_eq!(image_reading(&vllm.prompt_token_ids), (493, 504 + 2));
        let (sglang, _, _) = WorkerMediaPipeline::new_sglang(settings, tokenizer)
            .await
            .unwrap()
            .process_sglang(vec![1, 128001, 2], vec![item])
            .await
            .unwrap();
        assert_eq!(image_reading(&sglang), (169, 171 + 2));
    }

    /// A Step5-VL checkpoint, served by the same processor, keeps the crop
    /// window of the configs as they stand: a 728 x 728 image expands to the
    /// view and four crops (493 image tokens, 504 in its layout) on an SGLang
    /// worker and for SGLang pools alike.
    #[tokio::test]
    async fn step5_vl_keeps_the_crop_window_of_its_configs_on_sglang() {
        let (dir, tokenizer, url) = step3_checkpoint("step5_vl");
        let settings = pipeline_settings(dir.path().to_str().unwrap());
        let item = WorkerMediaItem::new(Modality::Image, url.clone());
        let (worker, _, _) = WorkerMediaPipeline::new_sglang(settings.clone(), tokenizer.clone())
            .await
            .unwrap()
            .process_sglang(vec![1, 128001, 2], vec![item])
            .await
            .unwrap();
        assert_eq!(image_reading(&worker), (493, 504 + 2));
        let pipeline = WorkerMediaPipeline::new(settings, tokenizer).await.unwrap();
        assert_eq!(
            routed_reading(&pipeline, &url, Some(RuntimeType::Sglang)).await,
            (493, 504 + 2)
        );
    }

    /// The router's own pipeline reads the crop window boundary of the one
    /// runtime the request's pools run: a 728 x 728 Step3-VL image expands to
    /// the view alone (169 image tokens, 171 in its layout) for SGLang pools,
    /// to the view and four crops (493, 504) for vLLM pools, and as the
    /// configs stand (493, 504) where the pools mix runtimes.
    #[tokio::test]
    async fn the_routers_pipeline_takes_the_crop_window_boundary_of_the_pools_runtime() {
        let (dir, tokenizer, url) = step3_checkpoint("step3_vl");
        let pipeline =
            WorkerMediaPipeline::new(pipeline_settings(dir.path().to_str().unwrap()), tokenizer)
                .await
                .unwrap();
        for (runtime, reading) in [
            (Some(RuntimeType::Sglang), (169, 171 + 2)),
            (Some(RuntimeType::Vllm), (493, 504 + 2)),
            (None, (493, 504 + 2)),
        ] {
            assert_eq!(
                routed_reading(&pipeline, &url, runtime).await,
                reading,
                "{runtime:?}"
            );
        }
    }

    /// A checkpoint of the Step3-VL processor under `model_type` in a
    /// temporary directory, the tokenizer of its image tokens, and a 728 x
    /// 728 image as a data URL.
    fn step3_checkpoint(model_type: &str) -> (tempfile::TempDir, Arc<MockTokenizer>, String) {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"model_type":"{model_type}","image_token_id":128001}}"#),
        )
        .unwrap();
        for name in ["tokenizer.json", "tokenizer_config.json"] {
            std::fs::write(dir.path().join(name), "{}").unwrap();
        }
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(&[
            ("<im_start>", 128000),
            ("<im_patch>", 128001),
            ("<im_end>", 128002),
            ("<patch_start>", 128003),
            ("<patch_newline>", 128004),
            ("<patch_end>", 128005),
        ]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(728, 728)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let url = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(bytes.into_inner())
        );
        (dir, tokenizer, url)
    }

    /// The image tokens of a prompt and its length.
    fn image_reading(ids: &[u32]) -> (usize, usize) {
        (ids.iter().filter(|&&id| id == 128001).count(), ids.len())
    }

    /// [`image_reading`] of the prompt the router's pipeline expands for one
    /// image at `url`, for pools that run `runtime`.
    async fn routed_reading(
        pipeline: &WorkerMediaPipeline,
        url: &str,
        runtime: Option<RuntimeType>,
    ) -> (usize, usize) {
        let plan = MediaPlan::new(vec![MediaContentPart::ImageUrl {
            url: url.to_owned().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }]);
        let routed = super::super::process::process_multimodal_plan(
            plan,
            &pipeline.model_id,
            pipeline.tokenizer.as_ref(),
            vec![1, 128001, 2],
            &pipeline.components,
            CONFIG_KEY,
            &pipeline.model_dir,
            pipeline.assembly.image_wire_dtype(),
            None,
            llm_multimodal::TransparencyPolicy::CompositeOverWhite,
            runtime,
            None,
        )
        .await
        .unwrap();
        image_reading(&routed.expanded_token_ids)
    }
}

#[cfg(test)]
mod processor_kwargs_tests {
    use super::*;

    fn kwargs(value: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
        match value {
            serde_json::Value::Object(map) => map,
            other => panic!("not an object: {other}"),
        }
    }

    #[test]
    fn processor_kwargs_lay_over_every_preprocessor_config() {
        let loaded = MultimodalModelConfig::new(
            serde_json::json!({"model_type": "qwen3_vl"}),
            PreProcessorConfig {
                max_pixels: Some(10),
                ..Default::default()
            },
            Some(PreProcessorConfig::default()),
        );
        assert!(apply_processor_kwargs(&loaded, &serde_json::Map::new())
            .unwrap()
            .is_none());

        let overridden = apply_processor_kwargs(
            &loaded,
            &kwargs(serde_json::json!({"max_pixels": 20, "min_pixels": 4})),
        )
        .unwrap()
        .unwrap();
        assert_eq!(overridden.preprocessor_config.max_pixels, Some(20));
        assert_eq!(overridden.preprocessor_config.min_pixels, Some(4));
        assert_eq!(
            overridden.video_preprocessor_config.unwrap().max_pixels,
            Some(20)
        );
    }

    /// A glm53_flash config whose mean and std are nested under
    /// `media_proc_cfg`, given a `null` override of either, still makes its
    /// vision processor for image and video: the overlay reads the config
    /// back without applying the nested object, so the typed field is empty
    /// beside a nested value that reads.
    #[test]
    fn a_null_override_beside_a_nested_mean_or_std_still_makes_the_processor() {
        let model = serde_json::json!({"model_type": "glm53_flash", "image_token_id": 154854});
        let preprocessor = PreProcessorConfig::from_json(
            r#"{"media_proc_cfg": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}}"#,
        )
        .unwrap();
        let loaded =
            MultimodalModelConfig::new(model.clone(), preprocessor.clone(), Some(preprocessor));
        let tokenizer = llm_tokenizer::MockTokenizer::new();
        let metadata = ModelMetadata {
            model_id: "glm-5.3-flash",
            tokenizer: &RegistryTokenizer(&tokenizer),
            config: &model,
        };
        let registry = ModelRegistry::default();
        let spec = registry.lookup(&metadata).expect("the glm53_flash spec");
        for key in ["image_mean", "image_std"] {
            let overridden =
                apply_processor_kwargs(&loaded, &kwargs(serde_json::json!({ key: null })))
                    .unwrap()
                    .unwrap();
            for (modality, read) in [
                (Modality::Image, &overridden.preprocessor_config),
                (
                    Modality::Video,
                    overridden.video_preprocessor_config.as_ref().unwrap(),
                ),
            ] {
                if let Err(error) = spec.vision_processor(&model, read, modality) {
                    panic!("{key} null, {modality}: {error}");
                }
            }
        }
    }

    /// A knob the engine's processor takes and this pipeline has no field
    /// for would silently change the pixels; it is refused by name.
    #[test]
    fn unknown_processor_kwargs_are_refused_by_name() {
        let loaded = MultimodalModelConfig::new(
            serde_json::json!({"model_type": "qwen3_vl"}),
            PreProcessorConfig::default(),
            None,
        );
        let error = apply_processor_kwargs(
            &loaded,
            &kwargs(serde_json::json!({"fps": 2, "max_pixels": 1, "num_frames": 8})),
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(r#"["fps", "num_frames"]"#), "{message}");
        assert!(message.contains("--mm-processor inprocess"), "{message}");
    }
}

#[cfg(test)]
mod unsupported_model_tests {
    use llm_tokenizer::MockTokenizer;

    use super::{tests::pipeline_settings, *};

    /// A spec whose encoder inputs vLLM does not read never preprocesses for
    /// this vLLM worker: the pipeline refuses to start.
    #[tokio::test]
    async fn a_spec_vllm_cannot_read_is_refused_at_startup() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "NemotronH_Nano_Omni_Reasoning_V3"}"#,
        )
        .unwrap();
        let path = dir.path().to_str().unwrap().to_string();
        let settings = pipeline_settings(&path);
        let error = WorkerMediaPipeline::new(settings, Arc::new(MockTokenizer::default()))
            .await
            .err()
            .expect("a spec vLLM cannot read");
        let message = format!("{error:#}");
        assert!(message.contains("format vLLM does not read"), "{message}");
        assert!(message.contains("--mm-processor inprocess"), "{message}");
    }

    /// A family without a spec is refused in the terms an operator acts on:
    /// the model type and architectures, the served name, the families the
    /// pipeline supports and the modes that would start the deployment; the
    /// loader's directory (a cache path under a streaming loader) comes last.
    #[tokio::test]
    async fn a_family_without_a_spec_is_refused_by_model_type_with_the_supported_families() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "quux", "architectures": ["QuuxForConditionalGeneration"]}"#,
        )
        .unwrap();
        let path = dir.path().to_str().unwrap().to_string();
        let settings = WorkerMediaSettings {
            served_model_name: Some("m6".to_string()),
            ..pipeline_settings(&path)
        };
        let error = WorkerMediaPipeline::new(settings, Arc::new(MockTokenizer::default()))
            .await
            .err()
            .expect("no spec for this family");
        let message = format!("{error:#}");
        assert!(message.contains(r#"model_type "quux""#), "{message}");
        assert!(
            message.contains("QuuxForConditionalGeneration"),
            "{message}"
        );
        assert!(message.contains(r#"served as "m6""#), "{message}");
        for family in ["qwen3_vl", "kimi_k3", "llama4"] {
            assert!(message.contains(family), "{family} missing: {message}");
        }
        assert!(message.contains("--mm-processor inprocess"), "{message}");
        assert!(
            message.find("model_type").unwrap() < message.find(&path).unwrap(),
            "the path is the last detail: {message}"
        );
    }

    /// A served name that is the path itself is not repeated.
    #[test]
    fn the_served_name_is_omitted_when_it_is_the_path() {
        let settings = WorkerMediaSettings {
            served_model_name: Some("/models/x".to_string()),
            ..pipeline_settings("/models/x")
        };
        let message = unsupported_model_message(
            &settings,
            &serde_json::json!({"model_type": "gemma4"}),
            &["qwen_vl", "llava"],
        );
        assert_eq!(
            message,
            "multimodal processing is not supported for model_type \"gemma4\"; the smg pipeline \
             supports: llava, qwen_vl; use --mm-processor inprocess or redis to process media \
             with the engine's own processors, or off (model path: /models/x)"
        );
    }

    /// A loader rule the pipeline cannot follow refuses only a spec that
    /// samples the way the loader does; the rate-based samplers never did.
    #[test]
    fn a_loader_rule_refuses_only_a_spec_that_samples_like_the_loader() {
        let loader = FrameSampling::UpTo { max_frames: 32 };
        let message = loader_rule_conflict(Some("--media-io-kwargs video.fps=2"), "gemma4", loader)
            .expect("the loader-style spec is refused");
        assert!(
            message.starts_with("--media-io-kwargs video.fps=2 changes"),
            "{message}"
        );
        assert!(
            message.contains("gemma4 pipeline samples the way the loader does"),
            "{message}"
        );
        assert!(message.contains("--mm-processor inprocess"), "{message}");
        for sampling in [FrameSampling::Even, FrameSampling::Interval] {
            assert_eq!(
                loader_rule_conflict(
                    Some("VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic"),
                    "qwen3_vl",
                    sampling
                ),
                None,
                "{sampling:?} never followed the loader"
            );
        }
        assert_eq!(loader_rule_conflict(None, "gemma4", loader), None);
    }

    /// A start that states a loader rate walks a clip of the interval walk at
    /// that rate, the rate the engine's own loader reads: a clip of twelve
    /// seconds gives 25 frames at the rate 2 where the spec's default of 1
    /// gives 13.
    /// A value the loader takes for no rate, a start that states none and
    /// every other sampler keep the default.
    #[tokio::test]
    async fn the_interval_walk_follows_the_rate_the_start_states() {
        let dir = tempfile::Builder::new()
            .prefix("minimax-m3-")
            .tempdir()
            .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"minimax_m3_vl","image_token_index":32000,"video_token_index":32003}"#,
        )
        .unwrap();
        let settings = WorkerMediaSettings {
            video_loader_rule: Some("--media-io-kwargs video.fps=2".to_string()),
            ..pipeline_settings(dir.path().to_str().unwrap())
        };
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(&[
            ("]<]image[>[", 32000),
            ("]<]start of image[>[", 32001),
            ("]<]end of image[>[", 32002),
            ("]<]video[>[", 32003),
        ]));
        let pipeline = WorkerMediaPipeline::new(settings, tokenizer).await.unwrap();
        assert_eq!(pipeline.components.video_start_fps, Some(2.0));
        let frames = |sample_fps| {
            let walk = llm_multimodal::VideoFetchConfig {
                sample_fps,
                sampling: FrameSampling::Interval,
                ..Default::default()
            };
            llm_multimodal::media::sampled_frame_indices(360, 30.0, walk).len()
        };
        assert_eq!((frames(1.0), frames(2.0)), (13, 25));

        let stated = "--media-io-kwargs video.fps=2";
        for (rule, rate) in [
            (Some(stated), Some(2.0)),
            (
                Some("VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic; --media-io-kwargs video.fps=0.5"),
                Some(0.5),
            ),
            (Some("--media-io-kwargs video.fps=-1"), None),
            (Some("--media-io-kwargs video.fps=10"), None),
            (Some("--media-io-kwargs video.fps=fast"), None),
            (Some("--media-io-kwargs video.num_frames=8"), None),
            (None, None),
        ] {
            assert_eq!(
                interval_walk_start_fps(rule, FrameSampling::Interval),
                rate,
                "{rule:?}"
            );
        }
        assert_eq!(
            interval_walk_start_fps(Some(stated), FrameSampling::Even),
            None
        );
    }

    /// A stated rate the interval walk does not take is named in one warning
    /// with its key and the range, zero and the negatives too. The engine's
    /// own default, `-1`, and a rate inside the range, its edges included,
    /// stay silent.
    #[test]
    fn a_start_rate_the_interval_walk_does_not_take_is_warned() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        for (stated, rate, warned) in [
            ("0.2", Some(0.2), false),
            ("5", Some(5.0), false),
            ("-1", None, false),
            ("-1.0", None, false),
            ("0", None, true),
            ("-2", None, true),
            ("0.19", None, true),
            ("5.01", None, true),
            ("NaN", None, true),
            ("fast", None, true),
        ] {
            let rule = format!("--media-io-kwargs video.fps={stated}");
            assert_eq!(
                interval_walk_start_fps(Some(&rule), FrameSampling::Interval),
                rate,
                "{stated}"
            );
            let field = format!("stated=\"{stated}\"");
            logs.assert(|lines: &[&str]| {
                let said: Vec<&&str> = lines.iter().filter(|line| line.contains(&field)).collect();
                let named = said
                    .iter()
                    .filter(|line| line.contains("video.fps") && line.contains("0.2 to 5"))
                    .count();
                if (said.len(), named) == (usize::from(warned), usize::from(warned)) {
                    Ok(())
                } else {
                    Err(format!("{stated}: {said:?}"))
                }
            });
        }
    }

    /// A family on the engine's default loader passes the rules that loader
    /// never reads: the kwarg naming that loader itself, a non-positive rate
    /// (no rate to it, as its own default is) and the keys of the loaders the
    /// engine registers for a processor class; a rule it does read is refused
    /// beside them, alone in the message, and a rate it cannot read counts as
    /// one.
    #[test]
    fn a_default_loader_family_passes_the_keys_its_loader_never_reads() {
        let loader = FrameSampling::UpTo { max_frames: 32 };
        for unread in [
            "--media-io-kwargs video.video_backend=opencv",
            "--media-io-kwargs video.fps=0",
            "--media-io-kwargs video.fps=-1",
            "--media-io-kwargs video.fps=0.0",
            "--media-io-kwargs video.max_frames=64",
            "--media-io-kwargs video.min_frames=8",
            "--media-io-kwargs video.temporal_patch_size=4",
            "--media-io-kwargs video.video_backend=opencv; --media-io-kwargs video.max_frames=64",
        ] {
            assert_eq!(
                loader_rule_conflict(Some(unread), "gemma4", loader),
                None,
                "{unread} is no change for the default loader"
            );
        }
        for (rules, read) in [
            (
                "--media-io-kwargs video.video_backend=opencv; --media-io-kwargs video.fps=2",
                "--media-io-kwargs video.fps=2",
            ),
            (
                "--media-io-kwargs video.max_frames=64; --media-io-kwargs video.fps=2.5",
                "--media-io-kwargs video.fps=2.5",
            ),
            (
                "--media-io-kwargs video.min_frames=8; --media-io-kwargs video.video_backend=x",
                "--media-io-kwargs video.video_backend=x",
            ),
            (
                "--media-io-kwargs video.fps=0; VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic",
                "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic",
            ),
            (
                "--media-io-kwargs video.fps=two",
                "--media-io-kwargs video.fps=two",
            ),
        ] {
            let message = loader_rule_conflict(Some(rules), "gemma4", loader)
                .expect("the rule the default loader reads is refused");
            assert!(message.starts_with(&format!("{read} changes")), "{message}");
        }
    }

    /// A family whose loader the engine registers for its processor class
    /// (the stepped groups of the Qwen2-VL line and of Qwen3-Omni) is refused
    /// for a launch-flag rule, which reaches that loader, and not for the
    /// environment variable, which names the engine's default loader alone;
    /// the refusal names the flag rules only. The default-loader family keeps
    /// refusing both.
    #[test]
    fn a_per_class_loader_family_is_refused_for_the_flag_rules_alone() {
        let stepped = FrameSampling::SteppedGroups {
            temporal_patch_size: 2,
            max_frames: 768,
        };
        let environment = "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic";
        let both = "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic; --media-io-kwargs video.fps=2";
        for family in ["qwen_vl", "qwen3_omni"] {
            // An explicit kwarg swaps the per-class loader whatever it names,
            // the default loader included.
            for flag in [
                "--media-io-kwargs video.fps=1",
                "--media-io-kwargs video.fps=0",
                "--media-io-kwargs video.max_frames=64",
                "--media-io-kwargs video.min_frames=8",
                "--media-io-kwargs video.temporal_patch_size=4",
                "--media-io-kwargs video.video_backend=x",
                "--media-io-kwargs video.video_backend=opencv",
            ] {
                let message = loader_rule_conflict(Some(flag), family, stepped)
                    .expect("the flag rule is refused");
                assert!(message.starts_with(&format!("{flag} changes")), "{message}");
                assert!(
                    message.contains(&format!(
                        "{family} pipeline samples the way the loader does"
                    )),
                    "{message}"
                );
            }
            assert_eq!(
                loader_rule_conflict(Some(environment), family, stepped),
                None,
                "the environment variable never reaches {family}'s per-class loader"
            );
            let message = loader_rule_conflict(Some(both), family, stepped)
                .expect("the flag rule is refused");
            assert!(
                message.starts_with("--media-io-kwargs video.fps=2 changes"),
                "{message}"
            );
            assert!(!message.contains(environment), "{message}");
        }
        let loader = FrameSampling::UpTo { max_frames: 32 };
        let message = loader_rule_conflict(Some(both), "gemma4", loader)
            .expect("the default-loader family is refused for both");
        assert!(message.starts_with(&format!("{both} changes")), "{message}");
        assert_eq!(loader_rule_conflict(None, "qwen_vl", stepped), None);
    }

    /// The GLM-5 family samples by the rate walk of its own loader, which the
    /// engine registers for the family's video processor class: a launch-flag
    /// rule reaches that loader (`video.fps` moves the walk's rate,
    /// `max_frames` and `temporal_patch_size` its bounds, an explicit
    /// `video.video_backend` replaces the loader, the default one included;
    /// `min_frames`, which that loader ignores, is refused with them rather
    /// than told apart by key) and the environment variable never does, so the
    /// family is refused for the flag rules alone, like the stepped-groups
    /// families.
    #[test]
    fn the_rate_walk_family_is_refused_for_the_flag_rules_alone() {
        let walk = FrameSampling::RateWalk {
            max_frames: 2048,
            temporal_patch_size: 2,
        };
        let environment = "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic";
        for flag in [
            "--media-io-kwargs video.fps=1",
            "--media-io-kwargs video.video_backend=x",
            "--media-io-kwargs video.video_backend=opencv",
            "--media-io-kwargs video.max_frames=64",
            "--media-io-kwargs video.temporal_patch_size=4",
            "--media-io-kwargs video.min_frames=4",
        ] {
            let message = loader_rule_conflict(Some(flag), "glm53_flash", walk)
                .expect("the flag rule is refused");
            assert!(message.starts_with(&format!("{flag} changes")), "{message}");
            assert!(
                message.contains("glm53_flash pipeline samples the way the loader does"),
                "{message}"
            );
        }
        assert_eq!(
            loader_rule_conflict(Some(environment), "glm53_flash", walk),
            None,
            "the environment variable never reaches the family's own loader"
        );
        let both = format!("{environment}; --media-io-kwargs video.fps=2");
        let message = loader_rule_conflict(Some(&both), "glm53_flash", walk)
            .expect("the flag rule is refused");
        assert!(
            message.starts_with("--media-io-kwargs video.fps=2 changes"),
            "{message}"
        );
        assert!(!message.contains(environment), "{message}");
        assert_eq!(loader_rule_conflict(None, "glm53_flash", walk), None);
    }

    /// The Qwen3-VL family samples by the rounded even spread of its own
    /// loader, which the engine registers for the family's video processor
    /// class: a launch-flag rule reaches that loader (`video.fps` moves its
    /// rate, a non-positive one included, `min_frames` and `max_frames` its
    /// bounds, an explicit `video.video_backend` replaces the loader, the
    /// default one included; `temporal_patch_size`, which that loader ignores,
    /// is refused with them rather than told apart by key) and the environment
    /// variable never does, so the family is refused for the flag rules alone,
    /// like the stepped-groups and rate-walk families.
    #[test]
    fn the_even_rounded_family_is_refused_for_the_flag_rules_alone() {
        let spread = FrameSampling::EvenRounded;
        let environment = "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic";
        for flag in [
            "--media-io-kwargs video.fps=1",
            "--media-io-kwargs video.fps=0",
            "--media-io-kwargs video.min_frames=8",
            "--media-io-kwargs video.max_frames=64",
            "--media-io-kwargs video.temporal_patch_size=4",
            "--media-io-kwargs video.video_backend=x",
            "--media-io-kwargs video.video_backend=opencv",
        ] {
            let message = loader_rule_conflict(Some(flag), "qwen3_vl", spread)
                .expect("the flag rule is refused");
            assert!(message.starts_with(&format!("{flag} changes")), "{message}");
            assert!(
                message.contains("qwen3_vl pipeline samples the way the loader does"),
                "{message}"
            );
        }
        assert_eq!(
            loader_rule_conflict(Some(environment), "qwen3_vl", spread),
            None,
            "the environment variable never reaches the family's own loader"
        );
        let both = format!("{environment}; --media-io-kwargs video.fps=2");
        let message = loader_rule_conflict(Some(&both), "qwen3_vl", spread)
            .expect("the flag rule is refused");
        assert!(
            message.starts_with("--media-io-kwargs video.fps=2 changes"),
            "{message}"
        );
        assert!(!message.contains(environment), "{message}");
        assert_eq!(loader_rule_conflict(None, "qwen3_vl", spread), None);
    }

    /// A rule that resamples the engine's default loader's frames at a rate
    /// takes those frames as that loader picked them, so the rules the default
    /// loader reads reach it and the keys that loader never reads pass, as for
    /// the default loader itself. No family on the registry samples this way
    /// today (the GLM-5 family moved to its own loader's walk); the variant
    /// keeps its place in the classification.
    #[test]
    fn a_loader_then_rate_rule_is_refused_like_the_default_loader() {
        let loader_then_rate = FrameSampling::UpToThenRate {
            max_frames: 32,
            rate_max_frames: 2048,
        };
        let both = "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic; --media-io-kwargs video.fps=2";
        for read in [
            "--media-io-kwargs video.fps=1",
            "--media-io-kwargs video.video_backend=x",
            "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic",
            both,
        ] {
            let message = loader_rule_conflict(Some(read), "glm53_flash", loader_then_rate)
                .expect("a rule the default loader reads is refused");
            assert!(message.starts_with(&format!("{read} changes")), "{message}");
        }
        for unread in [
            "--media-io-kwargs video.video_backend=opencv",
            "--media-io-kwargs video.fps=0",
            "--media-io-kwargs video.max_frames=64",
        ] {
            assert_eq!(
                loader_rule_conflict(Some(unread), "glm53_flash", loader_then_rate),
                None,
                "{unread} is no change for the default loader's frames"
            );
        }
        assert_eq!(
            loader_rule_conflict(None, "glm53_flash", loader_then_rate),
            None
        );
    }

    /// The loader rule matters only to a pipeline that can be handed a video:
    /// a spec without the modality or an engine limit of 0 never samples one.
    #[test]
    fn the_loader_rule_is_moot_without_video() {
        let at = |limit| {
            HashMap::from([(
                Modality::Video,
                ItemLimit {
                    limit,
                    source: ItemLimitSource::Spec,
                },
            )])
        };
        assert!(!serves_video(&HashMap::new()), "no video in the spec");
        assert!(!serves_video(&at(0)), "an engine limit of 0");
        assert!(serves_video(&at(1)));
    }

    /// Nor is the rate the start states read there: a value the interval
    /// walk does not take draws no warning from a pipeline that walks no
    /// clip, and the one warning from a pipeline that can be handed one.
    #[tokio::test]
    async fn a_start_rate_is_read_only_where_a_video_can_be_handed_in() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let dir = tempfile::Builder::new()
            .prefix("minimax-m3-")
            .tempdir()
            .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"minimax_m3_vl","image_token_index":32000,"video_token_index":32003}"#,
        )
        .unwrap();
        for (stated, video_limit, warnings) in [("7", Some(0), 0), ("9", None, 1)] {
            let settings = WorkerMediaSettings {
                video_loader_rule: Some(format!("--media-io-kwargs video.fps={stated}")),
                engine_item_limits: video_limit
                    .map(|limit| HashMap::from([(Modality::Video, limit)]))
                    .unwrap_or_default(),
                ..pipeline_settings(dir.path().to_str().unwrap())
            };
            let tokenizer = Arc::new(MockTokenizer::new().with_tokens(&[
                ("]<]image[>[", 32000),
                ("]<]start of image[>[", 32001),
                ("]<]end of image[>[", 32002),
                ("]<]video[>[", 32003),
            ]));
            let pipeline = WorkerMediaPipeline::new(settings, tokenizer).await.unwrap();
            assert_eq!(pipeline.components.video_start_fps, None, "{stated}");
            let field = format!("stated=\"{stated}\"");
            logs.assert(|lines: &[&str]| {
                match lines.iter().filter(|line| line.contains(&field)).count() {
                    said if said == warnings => Ok(()),
                    said => Err(format!("{stated}: {said} warning lines, not {warnings}")),
                }
            });
        }
    }
}
