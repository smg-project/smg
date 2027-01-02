//! The Router's media pipeline run worker-side, so the engine receives what the Router would have
//! sent without the Router carrying the pixels.

use std::{
    borrow::Cow,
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

const CONFIG_KEY: &str = "worker";

/// The URL schemes the pipeline fetches: what the Router forwards by reference.
pub const SCHEMES: &str = "http,https,data";

/// How pixels are written for the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Normalized,
    /// The image's own `0..=255` bytes for an engine that normalizes on device (vLLM's
    /// `mm_device_do_normalize`), which would otherwise normalize twice.
    RawU8,
}

/// What a worker's pipeline is built from.
#[derive(Debug, Clone)]
pub struct WorkerMediaSettings {
    pub model_dir: String,
    pub tokenizer_dir: Option<String>,
    pub model_id: String,
    pub served_model_name: Option<String>,
    pub pixel_format: PixelFormat,
    pub encoder_dtype: String,
    /// A key the preprocessor config has no field for is refused at construction.
    pub processor_kwargs: serde_json::Map<String, serde_json::Value>,
    pub max_items: Option<usize>,
    pub engine_item_limits: HashMap<Modality, usize>,
    pub max_item_bytes: Option<usize>,
    pub allowed_domains: Option<Vec<String>>,
    pub fetch_timeout: Duration,
    pub video_fetch_timeout: Duration,
    pub fetch_retry: MediaFetchRetryConfig,
    /// `0` means every frame; `None` when unknown.
    pub video_frame_budget: Option<usize>,
    /// The engine's loader rules as the launcher reported them, several joined by `; `; `None` when
    /// it reported none.
    pub video_loader_rule: Option<String>,
    /// An item above the engine's encoder budget is refused here, since the engine would never
    /// schedule it; `None` when the launcher could not tell.
    pub encoder_budget: Option<usize>,
    /// When libjpeg-turbo cannot be loaded, `Require` refuses to construct the pipeline. `None`
    /// leaves it to `SMG_MM_TURBOJPEG`, read strictly, so an unreadable value refuses too.
    pub turbojpeg: Option<TurboJpegPolicy>,
    /// Expected `(patch_size, downsample_ratio)` advertised by the served model, verified
    /// against the effective image processor at startup when set.
    pub expected_vision_geometry: Option<(usize, usize)>,
}

const LOADER_FLAG_RULE: &str = "--media-io-kwargs ";

/// A non-positive `video.fps` is no rate to the default loader (vLLM's own default is `-1`), and a
/// rate it cannot read counts as one.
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

/// A rule that changes the loader a spec samples like would make the pipeline sample a clip unlike
/// the engine's own server, so it is refused. A per-class loader never reads the environment
/// variable (`VLLM_VIDEO_LOADER_BACKEND`), so only flag rules reach its specs.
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

/// The engine's own default, `-1`, states no rate and gets no warning.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemLimitSource {
    Engine,
    Flag,
    Env,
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

fn serves_video(item_limits: &HashMap<Modality, ItemLimit>) -> bool {
    item_limits
        .get(&Modality::Video)
        .is_some_and(|limit| limit.limit > 0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ItemLimit {
    limit: usize,
    source: ItemLimitSource,
}

/// Never above the engine's `--limit-mm-per-prompt`: the engine sizes its encoder budget by its
/// limit and refuses above it, so this worker must not accept more.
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

/// One `media_refs` item, with the per-item hints the request carried, which the pipeline applies
/// and bounds as it does on the Router.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerMediaItem {
    pub modality: Modality,
    pub url: String,
    pub detail: Option<ImageDetail>,
    pub hints: MediaItemHints,
}

impl WorkerMediaItem {
    /// Construct a plain item without per-item image detail overrides or hints.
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

/// The request's multimodal batches: the first is `mm_inputs`, the rest `extra_mm_inputs`.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerMediaOutput {
    pub prompt_token_ids: Vec<u32>,
    pub batches: Vec<vllm::MultimodalInputs>,
    pub identity: Option<vllm::MediaIdentity>,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct EncoderPixelBudgetExhausted(String);

struct EncoderPixels {
    dtype: EncoderDtype,
    copies: usize,
    reserve: Arc<dyn Fn(usize) -> Result<(), String> + Send + Sync>,
    planned: Arc<AtomicUsize>,
}

impl PreprocessAdmission for EncoderPixels {
    fn connector(&self, connector: &MediaConnector) -> Arc<MediaConnector> {
        let reserve = self.reserve.clone();
        Arc::new(connector.with_byte_reservation(move |bytes| reserve(bytes)))
    }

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
    fn admit_artifact(&self, bytes: usize) -> anyhow::Result<()> {
        self.reserve_bytes(
            bytes
                .saturating_sub(self.planned.load(Ordering::Relaxed))
                .saturating_mul(self.copies),
        )
    }

    fn reserve_bytes(&self, bytes: usize) -> anyhow::Result<()> {
        (self.reserve)(bytes).map_err(|message| EncoderPixelBudgetExhausted(message).into())
    }
}

/// Why a request was refused or failed, by whose fault.
#[derive(Debug, thiserror::Error)]
pub enum WorkerMediaError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    ResourceExhausted(String),
    /// The Router answers the request's own fault a 400 and its host's a 502, under `code`.
    #[error("{message}")]
    Media {
        fault: WorkerMediaFault,
        code: MediaErrorCode,
        message: String,
    },
    #[error("{0}")]
    Internal(String),
}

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
    /// Builds the pipeline for a vLLM engine; fails for an unsupported model, or for `RawU8` on a
    /// processor that produces normalized floats.
    pub async fn new(
        settings: WorkerMediaSettings,
        tokenizer: Arc<dyn TokenizerTrait>,
    ) -> anyhow::Result<Self> {
        Self::new_for_runtime(settings, tokenizer, RuntimeType::Vllm).await
    }

    /// Builds the pipeline for an SGLang engine; fails as [`Self::new`] does.
    pub async fn new_sglang(
        settings: WorkerMediaSettings,
        tokenizer: Arc<dyn TokenizerTrait>,
    ) -> anyhow::Result<Self> {
        Self::new_for_runtime(settings, tokenizer, RuntimeType::Sglang).await
    }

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
        // Read `SMG_MM_TURBOJPEG` strictly: the lazily resolved process settings would read an
        // unreadable value as the default.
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
        // The processors are built here so a preprocessor config they cannot serve stops the
        // engine's start rather than failing its requests.
        if item_limits
            .get(&Modality::Image)
            .is_some_and(|limit| limit.limit > 0)
        {
            let image_processor = vision_processors.image()?;
            if let Some((patch_size, ratio)) = settings.expected_vision_geometry {
                let resolved = image_processor.patch_downsample_geometry();
                anyhow::ensure!(
                    resolved == Some((patch_size, ratio)),
                    "the {spec_name} preprocessor resolves {}, which does not match the served \
                     model's vision geometry (patch_size={patch_size}, downsample_ratio={ratio}); \
                     remove the conflicting override from the model's preprocessor config",
                    resolved.map_or_else(
                        || "no patch geometry".to_string(),
                        |(p, r)| format!("patch_size={p}, downsample_ratio={r}"),
                    )
                );
            }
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
        let connector_config = MediaConnectorConfig {
            allowed_domains: settings.allowed_domains.clone(),
            allow_private_hosts: mm_settings().allow_private_media_hosts.value,
            allowed_local_media_path: None,
            fetch_timeout: settings.fetch_timeout,
            video_fetch_timeout: settings.video_fetch_timeout,
            fetch_retry: settings.fetch_retry,
        };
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
            modality_limit_overrides: item_limits
                .iter()
                .map(|(&modality, limit)| (modality, limit.limit))
                .collect(),
            processing: MmProcessingMode::Worker,
            drain_fetches_on_error: true,
            inflight: None,
            video_frame_budget: settings.video_frame_budget,
            video_start_fps,
            pixels_go_to: WorkerType::Regular,
            policy_registry: None,
        };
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
                shm_enabled: false,
                shm_min_bytes: usize::MAX,
                mm_hash_salt: processor_kwargs_hash(&settings.processor_kwargs).map(Cow::Owned),
            },
            spec_name,
            pixel_format: settings.pixel_format,
            max_item_bytes: settings.max_item_bytes,
            item_limits,
            encoder_budget: settings.encoder_budget,
        })
    }

    /// A hash of the settings that shape the media output, for the models whose SGLang decode can
    /// run without pixels; `None` for every other model.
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

    /// The per-request item limits in force and what set each, for the startup log: `image=8 (the
    /// engine's --limit-mm-per-prompt), ...`.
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

    /// Effective per-request item limit and its source description for `modality`, matching the
    /// limit enforced by `check_item_counts`.
    pub fn effective_item_limit(&self, modality: Modality) -> Option<(usize, String)> {
        self.item_limits
            .get(&modality)
            .map(|limit| (limit.limit, limit.source.describe(modality)))
    }

    /// The engine's video frame budget the pipeline samples under, if known.
    pub fn video_frame_budget(&self) -> Option<usize> {
        self.components.video_frame_budget
    }

    /// The engine's encoder budget the pipeline holds each item to, if known.
    pub fn encoder_budget(&self) -> Option<usize> {
        self.encoder_budget
    }

    /// Process one request's references against its prompt, which carries one un-expanded anchor
    /// token per item as the Router sent it.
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

    /// Run the shared fetch, sampling and token expansion pipeline, then encode SGLang's processor
    /// output rather than vLLM's feature contract.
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
        let (placeholders, model_config) = prepare_placeholder_tokens(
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
            Some(model_config),
            image_wire_dtype,
            None,
            super::transparency::runtime_transparency_policy(runtime),
            None,
            self.encoder_budget,
            pixels,
        )
        .await
        .map_err(classify)?;
        Ok(output)
    }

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

fn processor_kwargs_hash(kwargs: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    if kwargs.is_empty() {
        return None;
    }
    let mut canonical = serde_json::Value::Object(kwargs.clone());
    canonical.sort_all_objects();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"smg.vllm.processor_kwargs.v1\0");
    hasher.update(canonical.to_string().as_bytes());
    Some(hasher.finalize().to_hex().to_string())
}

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
    if super::process::ImageSizeRefused::is(&error) {
        return WorkerMediaError::Media {
            fault: WorkerMediaFault::Client,
            code: MediaErrorCode::InvalidRequest,
            message,
        };
    }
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
        Some(MultiModalError::Join(_) | MultiModalError::Media(_)) | None => {
            WorkerMediaError::Internal(message)
        }
    }
}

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

    /// Set to a non-empty value, the tests that decode a clip fail instead of skipping when ffmpeg
    /// or ffprobe is missing.
    const REQUIRE_VIDEO_TOOLS: &str = "SMG_REQUIRE_VIDEO_TOOLS";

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
            expected_vision_geometry: None,
        }
    }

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
        let videos =
            vec![
                WorkerMediaItem::new(Modality::Video, "data:video/mp4;base64,AAAA".to_string());
                3
            ];
        assert!(check_item_counts(&videos, &limits).is_ok());
    }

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
        assert_eq!(
            pipeline.effective_item_limit(Modality::Image),
            Some((1, "the engine's --limit-mm-per-prompt".to_string()))
        );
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

    #[tokio::test]
    async fn pipeline_refuses_an_item_above_the_engines_encoder_budget() {
        const PIXEL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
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
            expected_vision_geometry: None,
        };
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(tokens));
        let pipeline = WorkerMediaPipeline::new(settings, tokenizer).await.unwrap();
        (dir, pipeline)
    }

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

    #[tokio::test]
    async fn managed_encoder_preprocesses_deepseek_v41_images_and_honors_vision_config() {
        let dir = tempfile::Builder::new()
            .prefix("deepseek-v41-epd-")
            .tempdir()
            .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
                "architectures": ["DeepseekV41ForCausalLM"],
                "model_type": "deepseek_v41",
                "image_token_id": 129264,
                "vision_config": {
                    "model_type": "deepseek_v41_vision",
                    "num_hidden_layers": 32,
                    "hidden_size": 1024,
                    "patch_size": 14,
                    "downsample_ratio": 3,
                    "max_image_tokens": 1024,
                    "min_pixels": 295936,
                    "max_wh_ratio": null
                }
            }"#,
        )
        .unwrap();
        let settings = WorkerMediaSettings {
            encoder_dtype: "bfloat16".to_string(),
            ..pipeline_settings(dir.path().to_str().unwrap())
        };
        let tokenizer =
            Arc::new(MockTokenizer::new().with_tokens(&[("<｜deepseek_image｜>", 129264)]));
        let pipeline = WorkerMediaPipeline::new_sglang(settings, tokenizer)
            .await
            .unwrap();
        assert_eq!(pipeline.spec_name(), "deepseek_v41");

        let proc = llm_multimodal::vision::DeepseekV41Processor::new();
        let plan_a = proc.plan_image_grid(64, 48);
        let plan_b = proc.plan_image_grid(100, 100);
        let expected_tokens = vec![
            (plan_a.n_llm_h * (plan_a.n_llm_w + 1) + 2) as u32,
            (plan_b.n_llm_h * (plan_b.n_llm_w + 1) + 2) as u32,
        ];
        let total_patches = plan_a.n_vit_h * plan_a.n_vit_w + plan_b.n_vit_h * plan_b.n_vit_w;

        let (compact, handoff_bytes) = pipeline
            .process_sglang_encoder_compact(
                vec![
                    blank_png_item_with_size(64, 48),
                    blank_png_item_with_size(100, 100),
                ],
                64 * 1024 * 1024,
                1,
                |_| Ok(()),
            )
            .await
            .expect("DeepSeek-V4.1 managed encoder preprocessing succeeds");
        assert_eq!(compact.batches.len(), 1);
        let batch = &compact.batches[0];
        assert_eq!(batch.modality, "image");
        assert_eq!(batch.pixel_dtype, "bfloat16");
        assert_eq!(batch.pixel_shape, vec![total_patches as u32, 3, 14, 14]);
        assert_eq!(
            batch.grid_thw,
            vec![
                [1, plan_a.n_vit_h as i64, plan_a.n_vit_w as i64],
                [1, plan_b.n_vit_h as i64, plan_b.n_vit_w as i64],
            ]
        );
        assert_eq!(batch.placeholder_lengths, expected_tokens);
        assert_eq!(
            compact.embedding_tokens,
            expected_tokens.iter().map(|&n| u64::from(n)).sum::<u64>()
        );
        assert!(handoff_bytes >= batch.pixel_nbytes);

        // Extreme aspect surfaces the processor's own TransformError::ShapeError as a client error.
        let extreme = pipeline
            .process_sglang_encoder_compact(
                vec![blank_png_item_with_size(1, 50_000)],
                64 * 1024 * 1024,
                1,
                |_| Ok(()),
            )
            .await;
        assert!(
            matches!(
                extreme,
                Err(WorkerMediaError::Media {
                    fault: WorkerMediaFault::Client,
                    code: MediaErrorCode::InvalidRequest,
                    ..
                })
            ),
            "{extreme:?}"
        );

        // Checkpoint vision_config overrides take effect without preprocessor_config.json.
        let custom_dir = tempfile::Builder::new()
            .prefix("deepseek-v41-custom-")
            .tempdir()
            .unwrap();
        std::fs::write(
            custom_dir.path().join("config.json"),
            r#"{
                "model_type": "deepseek_v41",
                "image_token_id": 129264,
                "vision_config": {
                    "patch_size": 14,
                    "downsample_ratio": 3,
                    "max_image_tokens": 120,
                    "min_pixels": 1024,
                    "max_wh_ratio": null
                }
            }"#,
        )
        .unwrap();
        let custom_pipeline = WorkerMediaPipeline::new_sglang(
            WorkerMediaSettings {
                encoder_dtype: "bfloat16".to_string(),
                expected_vision_geometry: Some((14, 3)),
                ..pipeline_settings(custom_dir.path().to_str().unwrap())
            },
            Arc::new(MockTokenizer::new().with_tokens(&[("<｜deepseek_image｜>", 129264)])),
        )
        .await
        .unwrap();
        let (capped, _) = custom_pipeline
            .process_sglang_encoder_compact(
                vec![blank_png_item_with_size(1024, 1024)],
                64 * 1024 * 1024,
                1,
                |_| Ok(()),
            )
            .await
            .unwrap();
        assert!(capped.batches[0].placeholder_lengths[0] <= 120);

        // Incompatible Rust vs served model vision geometry fails at startup before readiness.
        std::fs::write(
            custom_dir.path().join("preprocessor_config.json"),
            r#"{"patch_size": 14, "downsample_ratio": 3}"#,
        )
        .unwrap();
        let mismatch_err = match WorkerMediaPipeline::new_sglang(
            WorkerMediaSettings {
                encoder_dtype: "bfloat16".to_string(),
                expected_vision_geometry: Some((16, 3)),
                ..pipeline_settings(custom_dir.path().to_str().unwrap())
            },
            Arc::new(MockTokenizer::new().with_tokens(&[("<｜deepseek_image｜>", 129264)])),
        )
        .await
        {
            Ok(_) => panic!("expected startup geometry mismatch error"),
            Err(err) => err,
        };
        let mismatch_msg = format!("{mismatch_err:#}");
        assert!(
            mismatch_msg.contains("patch_size=14, downsample_ratio=3")
                && mismatch_msg.contains("does not match the served model's vision geometry")
                && mismatch_msg.contains("patch_size=16, downsample_ratio=3")
                && mismatch_msg.contains("remove the conflicting override"),
            "{mismatch_msg}"
        );
    }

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
        assert!(batch.flat_keys.contains_key("pixel_values"));
        assert!(stripped.flat_keys.is_empty());

        let output = pipeline
            .process(vec![1, 32000, 2], items.to_vec(), false)
            .await
            .unwrap();
        assert!(output.identity.is_none());
    }

    #[tokio::test]
    async fn sglang_mixed_media_preserves_interleaved_anchors() {
        if !video_tools_available() {
            return;
        }
        let (_dir, pipeline) = glm_video_test_pipeline().await;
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
        // Pinned whole: an emptied list passes any check over its members.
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
                    None,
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

    fn hints(max_long_side_pixel: Option<u32>, fps: Option<f64>) -> MediaItemHints {
        MediaItemHints {
            max_long_side_pixel,
            fps,
            detail: None,
        }
    }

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
        let no_decoder = anyhow::Error::new(VideoDecoderUnavailable {
            why: "ffmpeg executable not found; install ffmpeg to decode video_url inputs",
        })
        .context("Failed to process the plan");
        assert!(matches!(
            classify(no_decoder),
            WorkerMediaError::Internal(message) if message.contains("ffmpeg executable not found")
        ));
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

    fn image_reading(ids: &[u32]) -> (usize, usize) {
        (ids.iter().filter(|&&id| id == 128001).count(), ids.len())
    }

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
            None,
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

    #[tokio::test]
    async fn processor_kwargs_partition_vllm_mm_hashes_from_default() {
        use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
        use llm_tokenizer::MockTokenizer;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "deepseek_v41", "image_token_id": 129264}"#,
        )
        .unwrap();
        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(256, 256)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let url = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(png));
        let tokenizer: Arc<dyn TokenizerTrait> =
            Arc::new(MockTokenizer::new().with_tokens(&[("<｜deepseek_image｜>", 129264)]));

        let mut overridden_settings = tests::pipeline_settings(dir.path().to_str().unwrap());
        overridden_settings.model_id = "DeepSeek-V4.1-Flash-1214".to_string();
        overridden_settings.processor_kwargs = kwargs(serde_json::json!({"min_pixels": 65536}));
        let overridden = WorkerMediaPipeline::new(overridden_settings, Arc::clone(&tokenizer))
            .await
            .expect("overridden deepseek pipeline");

        let mut default_settings = tests::pipeline_settings(dir.path().to_str().unwrap());
        default_settings.model_id = "DeepSeek-V4.1-Flash-1214".to_string();
        let default = WorkerMediaPipeline::new(default_settings, tokenizer)
            .await
            .expect("default deepseek pipeline");

        let item = WorkerMediaItem::new(Modality::Image, url);
        let out_overridden = overridden
            .process(vec![1, 129264, 2], vec![item.clone()], false)
            .await
            .expect("process with min_pixels=65536");
        let out_default = default
            .process(vec![1, 129264, 2], vec![item], false)
            .await
            .expect("process with default min_pixels");

        assert_ne!(
            out_overridden.prompt_token_ids.len(),
            out_default.prompt_token_ids.len()
        );
        assert_ne!(
            out_overridden.batches[0].mm_hashes, out_default.batches[0].mm_hashes,
            "processor_kwargs overrides must partition vLLM mm_hashes from default preprocessing"
        );
    }
}

#[cfg(test)]
mod unsupported_model_tests {
    use llm_tokenizer::MockTokenizer;

    use super::{tests::pipeline_settings, *};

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

    #[test]
    fn a_per_class_loader_family_is_refused_for_the_flag_rules_alone() {
        let stepped = FrameSampling::SteppedGroups {
            temporal_patch_size: 2,
            max_frames: 768,
        };
        let environment = "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic";
        let both = "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic; --media-io-kwargs video.fps=2";
        for family in ["qwen_vl", "qwen3_omni"] {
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
