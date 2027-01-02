//! Multimodal processing core: fetch media, preprocess pixels, expand placeholder tokens, build the
//! lightweight [`MultimodalIntermediate`].

use std::{collections::HashMap, mem, sync::Arc, time::Instant};

use anyhow::{Context, Result};
use futures::{
    future::{join_all, try_join_all},
    StreamExt, TryStreamExt,
};
use llm_multimodal::{
    vision::processor::{with_video_memory_reservation, VideoMemoryReservation},
    AsyncMultiModalTracker, AudioClip, EncoderDtype, EncoderFieldLayouts, EncoderInput,
    FrameSampling, ImageFrame, MediaConnector, MediaItemInfo, Modality, ModelMetadata,
    ModelProcessorSpec, ModelSpecificValue, PlaceholderRange, PreProcessorConfig,
    PreprocessedEncoderInputs, PromptReplacement, TrackedMedia, TrackerOutput, TransformError,
    TransparencyPolicy, VideoClip, VideoClipOptions, VisionPreProcessor,
};
use llm_tokenizer::TokenizerTrait;
use ndarray::ArrayD;
use openai_protocol::worker::RuntimeType;
use parking_lot::Mutex;
use rayon::prelude::*;
use tracing::{debug, info, warn};

use super::{
    config::{MultimodalComponents, MultimodalModelConfig, VisionProcessors},
    encoder_budget::{
        check_image_size_feature_budget, check_image_wire_cap, check_item_feature_budget,
    },
    log_mm_timing_enabled,
    pixel_cache::{config_fingerprint, CachedPreprocessedItem, PixelCache, PixelCacheKey},
    plan::MediaPlan,
    transparency::frame_transparency,
    MediaBatch, MultimodalIntermediate, MultimodalOutput, PrecomputedMultimodalIntermediate,
    PromptBinding, RegistryTokenizer,
};
use crate::observability::metrics::Metrics;

#[path = "batch_image_cache.rs"]
mod batch_image_cache;

struct PreparedMultimodalPart {
    preprocessed: PreprocessedEncoderInputs,
    media: MediaBatch,
    prompt_replacements: Vec<PromptReplacement>,
    search_token_id: Option<u32>,
    placeholder_token_id: Option<u32>,
    field_layouts: EncoderFieldLayouts,
    keep_on_cpu_keys: Vec<String>,
    encoder_input_key: Option<String>,
    video_timestamps: Option<Vec<Option<Vec<f64>>>>,
}

pub(super) trait PreprocessAdmission: Send {
    fn connector(&self, connector: &MediaConnector) -> Arc<MediaConnector>;

    fn video_memory(&self) -> Option<VideoMemoryReservation> {
        None
    }

    /// Admit the prepared shapes before any processor materializes pixels.
    fn admit(
        &mut self,
        batches: &[MediaBatch],
        processors: &VisionProcessors,
        resizes_source_images: bool,
    ) -> Result<()>;
}

struct PlanContext<'a> {
    components: &'a MultimodalComponents,
    model_id: &'a str,
    model_type: Option<&'a str>,
    spec: &'a dyn ModelProcessorSpec,
    tokenizer_id: &'a str,
    model_config: &'a MultimodalModelConfig,
    vision_processors: Arc<VisionProcessors>,
    image_wire_dtype: Option<EncoderDtype>,
    /// `None` where the tensors travel beside the gateway's gRPC message, and the framing of that
    /// hop answers.
    image_wire_cap: Option<usize>,
    transparency: TransparencyPolicy,
    /// The engine's per-item bound in feature tokens, when known.
    encoder_budget: Option<usize>,
}

#[derive(Default)]
struct Timings {
    config_lookup_ms: f64,
    media_fetch_decode_ms: f64,
    preprocess_ms: f64,
    token_expand_ms: f64,
}

/// Preserves [`TransformError`] so worker-side classification can tell client media/shape refusals
/// from internal allocator/budget failures.
#[derive(Debug, thiserror::Error)]
#[error("{stage}: {source}")]
pub(crate) struct PreprocessingError {
    stage: &'static str,
    #[source]
    source: TransformError,
}

impl PreprocessingError {
    pub(crate) fn new(stage: &'static str, source: TransformError) -> Self {
        Self { stage, source }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("Image preprocessing failed: {0}")]
pub(crate) struct ImageSizeRefused(pub(crate) String);

impl ImageSizeRefused {
    pub(crate) fn is(error: &anyhow::Error) -> bool {
        error
            .chain()
            .any(|cause| cause.downcast_ref::<Self>().is_some())
    }
}

#[derive(Debug)]
pub(crate) struct VideoDecoderUnavailable {
    pub(crate) why: &'static str,
}

impl VideoDecoderUnavailable {
    pub(crate) fn is(error: &anyhow::Error) -> bool {
        error
            .chain()
            .any(|cause| cause.downcast_ref::<Self>().is_some())
    }
}

impl std::fmt::Display for VideoDecoderUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "video input cannot be decoded by this process: {}",
            self.why
        )
    }
}

impl std::error::Error for VideoDecoderUnavailable {}

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

struct Fetched {
    images: Vec<Arc<ImageFrame>>,
    videos: Vec<Arc<VideoClip>>,
    audios: Vec<Arc<AudioClip>>,
}

struct MediaCounts {
    images: usize,
    videos: usize,
    audios: usize,
    video_frames: usize,
}

impl Fetched {
    fn tracked<T>(
        output: &TrackerOutput,
        modality: Modality,
        pick: fn(&TrackedMedia) -> Option<&Arc<T>>,
    ) -> Vec<Arc<T>> {
        output
            .data
            .get(&modality)
            .map(|media_vec| media_vec.iter().filter_map(pick).cloned().collect())
            .unwrap_or_default()
    }

    fn of(output: &TrackerOutput) -> Self {
        Self {
            images: Self::tracked(output, Modality::Image, |m| match m {
                TrackedMedia::Image(frame) => Some(frame),
                _ => None,
            }),
            videos: Self::tracked(output, Modality::Video, |m| match m {
                TrackedMedia::Video(clip) => Some(clip),
                _ => None,
            }),
            audios: Self::tracked(output, Modality::Audio, |m| match m {
                TrackedMedia::Audio(clip) => Some(clip),
                _ => None,
            }),
        }
    }

    fn counts(&self) -> MediaCounts {
        MediaCounts {
            images: self.images.len(),
            videos: self.videos.len(),
            audios: self.audios.len(),
            video_frames: self
                .videos
                .first()
                .map_or(0, |video| clip_frame_count(video)),
        }
    }

    fn batches(self) -> Result<Vec<MediaBatch>> {
        let mut media_batches = Vec::with_capacity(3);
        if !self.images.is_empty() {
            media_batches.push(MediaBatch::Images(self.images));
        }
        if !self.videos.is_empty() {
            media_batches.push(MediaBatch::Videos(self.videos));
        }
        if !self.audios.is_empty() {
            media_batches.push(MediaBatch::Audios(self.audios));
        }
        if media_batches.is_empty() {
            return Err(anyhow::anyhow!(
                "No media was successfully fetched for multimodal request"
            ));
        }
        Ok(media_batches)
    }
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn process_multimodal_plan(
    plan: MediaPlan,
    model_id: &str,
    tokenizer: &dyn TokenizerTrait,
    token_ids: Vec<u32>,
    components: &MultimodalComponents,
    tokenizer_id: &str,
    tokenizer_source: &str,
    model_config: Option<Arc<MultimodalModelConfig>>,
    image_wire_dtype: Option<EncoderDtype>,
    image_wire_cap: Option<usize>,
    transparency: TransparencyPolicy,
    runtime: Option<RuntimeType>,
    encoder_budget: Option<usize>,
) -> Result<MultimodalOutput> {
    process_multimodal_plan_with_admission(
        plan,
        model_id,
        tokenizer,
        token_ids,
        components,
        tokenizer_id,
        tokenizer_source,
        model_config,
        image_wire_dtype,
        image_wire_cap,
        transparency,
        runtime,
        encoder_budget,
        None,
    )
    .await
}

#[expect(clippy::too_many_arguments)]
pub(super) async fn process_multimodal_plan_with_admission(
    plan: MediaPlan,
    model_id: &str,
    tokenizer: &dyn TokenizerTrait,
    token_ids: Vec<u32>,
    components: &MultimodalComponents,
    tokenizer_id: &str,
    tokenizer_source: &str,
    model_config: Option<Arc<MultimodalModelConfig>>,
    image_wire_dtype: Option<EncoderDtype>,
    image_wire_cap: Option<usize>,
    transparency: TransparencyPolicy,
    runtime: Option<RuntimeType>,
    encoder_budget: Option<usize>,
    admission: Option<&mut dyn PreprocessAdmission>,
) -> Result<MultimodalOutput> {
    if plan.count(Modality::Video) > 0 {
        if let Some(why) = llm_multimodal::missing_video_decoder() {
            return Err(VideoDecoderUnavailable { why }.into());
        }
    }
    let log_timing = log_mm_timing_enabled();
    let total_started = Instant::now();
    let mut timings = Timings::default();

    let config_started = Instant::now();
    let model_config = match model_config {
        Some(config) => config,
        None => {
            components
                .config_registry
                .get_or_load(tokenizer_id, tokenizer_source)
                .await?
        }
    };
    let model_type = model_config
        .config
        .get("model_type")
        .and_then(|v| v.as_str());
    let registry_tokenizer = RegistryTokenizer(tokenizer);
    let metadata = ModelMetadata {
        model_id,
        tokenizer: &registry_tokenizer,
        config: &model_config.config,
    };
    let spec = components
        .model_registry
        .lookup(&metadata)
        .ok_or_else(|| anyhow::anyhow!("Multimodal not supported for model: {model_id}"))?;
    let overlay = runtime.and_then(|runtime| model_config.for_runtime(spec, runtime));
    let model_config = overlay.as_ref().unwrap_or(&model_config);
    let vision_processors = model_config.vision_processors(spec);
    let transparency = frame_transparency(
        vision_processors.image().ok().map(|processor| &**processor),
        transparency,
    );
    timings.config_lookup_ms = elapsed_ms(config_started);
    let ctx = PlanContext {
        components,
        model_id,
        model_type,
        spec,
        tokenizer_id,
        model_config,
        vision_processors,
        image_wire_dtype,
        image_wire_cap,
        transparency,
        encoder_budget,
    };

    let media_started = Instant::now();
    let fetched = match &admission {
        Some(admission) => {
            let connector = admission.connector(&components.media_connector);
            fetch_media_from(plan, &ctx, connector).await?
        }
        None => fetch_media(plan, &ctx).await?,
    };
    timings.media_fetch_decode_ms = elapsed_ms(media_started);
    let counts = fetched.counts();
    let media_batches = fetched.batches()?;
    let present_modalities = media_batches
        .iter()
        .map(MediaBatch::modality)
        .collect::<Vec<_>>();
    log_fetched(&media_batches, counts.video_frames);

    let preprocess_started = Instant::now();
    let managed = admission.is_some();
    let video_memory = if let Some(admission) = admission {
        admission.admit(
            &media_batches,
            &ctx.vision_processors,
            spec.resizes_source_images(),
        )?;
        if present_modalities.contains(&Modality::Video) {
            admission.video_memory()
        } else {
            None
        }
    } else {
        None
    };
    let prepared_parts = prepare_parts(
        media_batches,
        &ctx,
        &metadata,
        tokenizer,
        managed,
        video_memory.as_ref(),
    )
    .await?;
    timings.preprocess_ms = elapsed_ms(preprocess_started);

    let expansion_started = Instant::now();
    let expanded = expand_prompt(&token_ids, &prepared_parts)?;
    timings.token_expand_ms = elapsed_ms(expansion_started);
    let original_tokens = token_ids.len();
    let expanded_tokens = expanded.token_ids.len();

    let intermediate = intermediate_of(prepared_parts, expanded.bindings, spec)?;

    let total_ms = elapsed_ms(total_started);
    for (stage, ms) in [
        ("config_lookup", timings.config_lookup_ms),
        ("media_fetch_decode", timings.media_fetch_decode_ms),
        ("preprocess", timings.preprocess_ms),
        ("token_expand", timings.token_expand_ms),
        ("total", total_ms),
    ] {
        Metrics::record_mm_processing_stage(model_id, stage, ms / 1000.0);
    }
    if log_timing {
        info!(
            modalities = ?present_modalities,
            image_count = counts.images,
            audio_count = counts.audios,
            video_count = counts.videos,
            video_frame_count = counts.video_frames,
            media_fetch_decode_ms = timings.media_fetch_decode_ms,
            config_lookup_ms = timings.config_lookup_ms,
            preprocess_ms = timings.preprocess_ms,
            token_expand_ms = timings.token_expand_ms,
            total_ms,
            original_tokens,
            expanded_tokens,
            "smg_mm_timing process_multimodal_plan"
        );
    }

    Ok(MultimodalOutput {
        expanded_token_ids: expanded.token_ids,
        intermediate,
    })
}

fn video_sampling(
    spec: &dyn ModelProcessorSpec,
    model_config: &MultimodalModelConfig,
    frame_budget: Option<usize>,
    start_fps: Option<f64>,
    request_fps: Option<f64>,
    request_frames: Option<usize>,
) -> (Option<f64>, FrameSampling) {
    let config = preprocessor_config_for(model_config, Modality::Video);
    let sampling = spec
        .video_frame_sampling_with(config)
        .with_frame_budget(frame_budget);
    let lowered = match (&sampling, request_frames) {
        (FrameSampling::UpTo { max_frames }, Some(count)) => (1..*max_frames).contains(&count),
        _ => false,
    };
    let request_fps = request_fps.filter(|fps| {
        matches!(sampling, FrameSampling::UpTo { .. }) || llm_multimodal::sample_fps_in_range(*fps)
    });
    (
        request_fps
            .or(start_fps)
            .or_else(|| spec.default_video_sample_fps_with(config)),
        if lowered {
            sampling.with_frame_budget(request_frames)
        } else {
            sampling
        },
    )
}

async fn fetch_media(plan: MediaPlan, ctx: &PlanContext<'_>) -> Result<Fetched> {
    fetch_media_from(plan, ctx, ctx.components.media_connector.clone()).await
}

async fn fetch_media_from(
    plan: MediaPlan,
    ctx: &PlanContext<'_>,
    connector: Arc<MediaConnector>,
) -> Result<Fetched> {
    let (sample_fps, frame_sampling) = video_sampling(
        ctx.spec,
        ctx.model_config,
        ctx.components.video_frame_budget,
        ctx.components.video_start_fps,
        plan.stated_video_fps(),
        plan.request_video_frames(),
    );
    let resizes = ctx.spec.resizes_source_images();
    let selected_resize = resizes
        && ctx
            .model_config
            .preprocessor_config
            .get_extra::<bool>(llm_multimodal::minimax_resize::SGLANG_RESIZE_KEY)
            .unwrap_or(false);
    let aligned_sizes = resizes && !selected_resize;
    let mut tracker = AsyncMultiModalTracker::new(connector)
        .with_drain_on_error(ctx.components.drain_fetches_on_error)
        .with_fetch_observer(
            Metrics::interned_model_label(ctx.model_id),
            Metrics::record_mm_fetch,
        )
        .with_default_video_sample_fps(sample_fps)
        .with_video_frame_sampling(frame_sampling)
        .with_image_transparency(ctx.transparency)
        .with_minimax_sglang_resize(selected_resize)
        .with_minimax_image_resize(aligned_sizes)
        .with_low_detail_image_long_side(ctx.spec.low_detail_image_long_side());

    for part in plan.into_parts(aligned_sizes) {
        tracker
            .push_part(part)
            .context("Failed to push content part")?;
    }

    let tracker_output: TrackerOutput = tracker
        .finalize()
        .await
        .context("Failed to finalize multimodal tracker")?;
    Ok(Fetched::of(&tracker_output))
}

fn log_fetched(media_batches: &[MediaBatch], video_frame_count: usize) {
    for batch in media_batches {
        match batch {
            MediaBatch::Images(images) => {
                debug!(
                    image_count = images.len(),
                    item_sizes = ?images.iter().map(|f| f.size()).collect::<Vec<_>>(),
                    "Fetched images for multimodal processing"
                );
            }
            MediaBatch::Videos(videos) => {
                debug!(
                    video_count = videos.len(),
                    frame_count = video_frame_count,
                    "Fetched video for multimodal processing"
                );
            }
            MediaBatch::Audios(audios) => {
                debug!(
                    audio_count = audios.len(),
                    "Fetched audios for multimodal processing"
                );
            }
        }
    }
}

async fn prepare_parts(
    media_batches: Vec<MediaBatch>,
    ctx: &PlanContext<'_>,
    metadata: &ModelMetadata<'_>,
    tokenizer: &dyn TokenizerTrait,
    managed: bool,
    video_memory: Option<&VideoMemoryReservation>,
) -> Result<Vec<PreparedMultimodalPart>> {
    let tasks = media_batches
        .iter()
        .map(|media| preprocess_modality(media, ctx, managed, video_memory));
    let preprocessed_parts = if managed && media_batches.len() > 1 {
        // A sibling's blocking work can still hold the managed request's lease.
        join_all(tasks)
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?
    } else {
        try_join_all(tasks).await?
    };

    media_batches
        .into_iter()
        .zip(preprocessed_parts)
        .map(|(media, preprocessed)| prepared_part(media, preprocessed, ctx, metadata, tokenizer))
        .collect()
}

fn prepared_part(
    media: MediaBatch,
    preprocessed: PreprocessedEncoderInputs,
    ctx: &PlanContext<'_>,
    metadata: &ModelMetadata<'_>,
    tokenizer: &dyn TokenizerTrait,
) -> Result<PreparedMultimodalPart> {
    let spec = ctx.spec;
    let modality = media.modality();
    debug!(
        ?modality,
        item_count = preprocessed.feature_token_counts.len(),
        total_tokens = preprocessed.feature_token_counts.iter().sum::<usize>(),
        "Multimodal preprocessing complete"
    );

    let media_info = media_item_infos(&media);
    check_item_feature_budget(
        modality,
        &preprocessed.feature_token_counts,
        &media_info,
        ctx.encoder_budget,
    )?;
    let preprocessor_config = preprocessor_config_for(ctx.model_config, modality);
    let prompt_replacements = spec
        .prompt_replacements_with_media(
            metadata,
            &preprocessed,
            modality,
            &media_info,
            preprocessor_config,
        )
        .map_err(|e| anyhow::anyhow!("Failed to compute prompt replacements: {e}"))?;
    let video_timestamps = if modality == Modality::Video {
        spec.video_timestamps(metadata, &preprocessed, &media_info, preprocessor_config)
            .map_err(|e| anyhow::anyhow!("Failed to compute video timestamps: {e}"))?
    } else {
        None
    };

    let media_count = media.len();
    anyhow::ensure!(
        preprocessed.feature_token_counts.len() == media_count,
        "Preprocessing item count mismatch for {modality}: {} media items, {} feature-token counts",
        media_count,
        preprocessed.feature_token_counts.len()
    );
    anyhow::ensure!(
        prompt_replacements.len() == media_count,
        "Prompt replacement count mismatch for {modality}: {} media items, {} replacements",
        media_count,
        prompt_replacements.len()
    );

    // The tokenizer's emitted ID (search_token_id) may differ from the model config's declared
    // placeholder_token_id for the same placeholder.
    let placeholder_token = spec
        .placeholder_token_for(metadata, modality)
        .map_err(|e| anyhow::anyhow!("Failed to get placeholder token: {e}"))?;
    let search_token_id = tokenizer.token_to_id(&placeholder_token);
    let placeholder_token_id: Option<u32> = match spec.placeholder_token_id_for(metadata, modality)
    {
        Ok(id) => Some(u32::try_from(id).map_err(|_| {
            anyhow::anyhow!("Invalid negative placeholder token ID {id} for modality {modality}")
        })?),
        Err(e) => {
            warn!(
                error = %e,
                ?search_token_id,
                "Failed to resolve placeholder_token_id from config, falling back to tokenizer lookup"
            );
            search_token_id
        }
    };

    Ok(PreparedMultimodalPart {
        preprocessed,
        media,
        prompt_replacements,
        search_token_id,
        placeholder_token_id,
        field_layouts: spec.encoder_field_layouts_for(modality),
        keep_on_cpu_keys: spec.keep_on_cpu_keys_for(modality),
        encoder_input_key: spec.encoder_input_key_for(modality),
        video_timestamps,
    })
}

fn expand_prompt(
    token_ids: &[u32],
    prepared_parts: &[PreparedMultimodalPart],
) -> Result<ExpandedMultimodalTokens> {
    let expansions = prepared_parts
        .iter()
        .map(|part| ModalityExpansion {
            modality: part.media.modality(),
            search_token_id: part.search_token_id,
            placeholder_token_id: part.placeholder_token_id,
            replacements: &part.prompt_replacements,
        })
        .collect::<Vec<_>>();
    let expanded = expand_tokens_for_modalities(token_ids, &expansions)?;
    let placeholder_count = expanded.bindings.iter().map(Vec::len).sum::<usize>();

    debug!(
        original_len = token_ids.len(),
        expanded_len = expanded.token_ids.len(),
        placeholder_count,
        modality_count = prepared_parts.len(),
        "Token expansion complete"
    );
    Ok(expanded)
}

fn intermediate_of(
    prepared_parts: Vec<PreparedMultimodalPart>,
    bindings: Vec<Vec<PromptBinding>>,
    spec: &dyn ModelProcessorSpec,
) -> Result<MultimodalIntermediate> {
    let image_prompt_tokens = image_prompt_tokens(
        prepared_parts
            .iter()
            .map(|part| (part.media.modality(), part.prompt_replacements.as_slice())),
    );
    let batches = prepared_parts
        .into_iter()
        .zip(bindings)
        .map(|(part, bindings)| PrecomputedMultimodalIntermediate {
            preprocessed: part.preprocessed,
            media: assembly_media(part.media),
            bindings,
            placeholder_token_id: part.placeholder_token_id,
            field_layouts: part.field_layouts,
            keep_on_cpu_keys: part.keep_on_cpu_keys,
            encoder_input_key: part.encoder_input_key,
            video_timestamps: part.video_timestamps,
        })
        .collect::<Vec<_>>();
    Ok(MultimodalIntermediate::try_new(batches)?
        .with_encoder_input_format(spec.encoder_input_format())
        .with_image_prompt_tokens(image_prompt_tokens)
        .with_language_model_reads_grids(spec.language_model_reads_grids()))
}

/// Assembly reads an audio clip for its hash alone; a solely held clip drops its bytes and samples
/// here so they are not held through worker selection.
fn assembly_media(mut media: MediaBatch) -> MediaBatch {
    if let MediaBatch::Audios(clips) = &mut media {
        for clip in clips.iter_mut().filter_map(Arc::get_mut) {
            clip.raw_bytes = Default::default();
            clip.decoded.samples = Vec::new();
        }
    }
    media
}

fn image_prompt_tokens<'a>(
    parts: impl IntoIterator<Item = (Modality, &'a [PromptReplacement])>,
) -> Option<u32> {
    parts
        .into_iter()
        .find(|(modality, _)| *modality == Modality::Image)
        .map(|(_, replacements)| {
            replacements.iter().fold(0u32, |tokens, replacement| {
                tokens.saturating_add(u32::try_from(replacement.tokens.len()).unwrap_or(u32::MAX))
            })
        })
}

async fn preprocess_modality(
    media: &MediaBatch,
    ctx: &PlanContext<'_>,
    managed: bool,
    video_memory: Option<&VideoMemoryReservation>,
) -> Result<PreprocessedEncoderInputs> {
    if let MediaBatch::Images(images) = media {
        if let Ok(processor) = ctx.vision_processors.image() {
            let refused =
                check_image_size_feature_budget(processor.as_ref(), images, ctx.encoder_budget)?;
            check_image_wire_cap(
                processor.as_ref(),
                images,
                ctx.image_wire_dtype,
                ctx.image_wire_cap,
            )
            .map_err(llm_multimodal::MultiModalError::Media)?;
            if let Some(refused) = refused {
                return Err(ImageSizeRefused(refused.to_string()).into());
            }
        }
    }
    if let Some(preprocessed) = cached_images(media, ctx, managed).await? {
        return Ok(preprocessed);
    }
    preprocess_batch(media, ctx, video_memory).await
}

async fn cached_images(
    media: &MediaBatch,
    ctx: &PlanContext<'_>,
    managed: bool,
) -> Result<Option<PreprocessedEncoderInputs>> {
    let MediaBatch::Images(images) = media else {
        return Ok(None);
    };
    let Some(cache) = &ctx.components.pixel_cache else {
        return Ok(None);
    };
    let processor = ctx.vision_processors.image();
    let independent = processor
        .as_ref()
        .is_ok_and(|processor| processor.supports_per_image_preprocessing());
    let batch_cache = ctx.image_wire_dtype == Some(EncoderDtype::BFloat16)
        && !images.is_empty()
        && processor.is_ok_and(|processor| processor.supports_bf16_batch_cache());
    let per_image_cache = images.len() == 1 || (images.len() < 32 && independent);
    if batch_cache {
        return batch_image_cache::preprocess(images, cache, ctx, !per_image_cache).await;
    }
    if !per_image_cache {
        return Ok(None);
    }
    let fingerprint = image_cache_fingerprint(ctx)?;
    let mut unique = HashMap::new();
    let mut positions: Vec<Vec<usize>> = Vec::new();
    let tasks = images
        .iter()
        .enumerate()
        .filter_map(|(position, image)| {
            let next = unique.len();
            let index = *unique
                .entry(PixelCacheKey {
                    image_hash: image.hash.clone(),
                    config_fingerprint: fingerprint,
                })
                .or_insert(next);
            if index == next {
                positions.push(vec![position]);
                Some(image)
            } else {
                positions[index].push(position);
                None
            }
        })
        .map(|image| {
            preprocess_image_cached(
                cache.clone(),
                image.clone(),
                ctx.vision_processors.clone(),
                ctx.model_id.to_string(),
                fingerprint,
                ctx.image_wire_dtype,
            )
        })
        .collect::<Vec<_>>();
    // Keep unique results aligned with their recorded positions.
    let parts = if managed {
        collect_started_images(tasks).await?
    } else {
        futures::stream::iter(tasks)
            .buffered(4)
            .try_collect::<Vec<_>>()
            .await?
    };
    let layouts = ctx
        .spec
        .encoder_field_layouts_for(Modality::Image)
        .model_specific;
    let image_count = images.len();
    on_pool(ctx.model_id, move || -> Result<_> {
        let mut ordered = vec![None; image_count];
        for (part, positions) in parts.into_iter().zip(positions) {
            let (&last, repeats) = positions
                .split_last()
                .context("Unique image has no position")?;
            for &position in repeats {
                ordered[position] = Some(part.clone());
            }
            ordered[last] = Some(part);
        }
        let parts = ordered
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .context("Missing image output position")?;
        PreprocessedEncoderInputs::concat_refs(
            &parts
                .iter()
                .map(|part| &part.preprocessed)
                .collect::<Vec<_>>(),
            &layouts,
        )
    })
    .await
    .context("Image batch assembly task panicked")?
    .context("Image batch assembly failed")
    .map(Some)
}

fn image_cache_fingerprint(ctx: &PlanContext<'_>) -> Result<u64> {
    ctx.model_config.image_fingerprint(
        ctx.tokenizer_id,
        ctx.model_id,
        ctx.image_wire_dtype,
        ctx.transparency,
        || {
            let config = serde_json::json!({
                "model_id": ctx.model_id,
                "model_type": ctx.model_type,
                "preprocessor_config": preprocessor_config_for(ctx.model_config, Modality::Image),
                // A one-pass result is only right for its own wire.
                "image_wire_dtype": ctx.image_wire_dtype.map(|dtype| dtype.to_string()),
                "transparency": ctx.transparency,
            });
            Ok(config_fingerprint(
                ctx.tokenizer_id,
                &config,
                &ctx.model_config.config,
            )?)
        },
    )
}

async fn on_pool<T: Send + 'static>(
    model_id: &str,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::result::Result<T, tokio::task::JoinError> {
    let model = Metrics::interned_model_label(model_id);
    on_pool_recording(work, move |waited| {
        Metrics::record_mm_processing_stage(&model, "pool_queue", waited);
    })
    .await
}

/// The wait is recorded on the pool thread, not the awaiting side, so dropped or panicking tasks
/// still record it; a request dropped while queued withdraws `work`.
async fn on_pool_recording<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
    record: impl FnOnce(f64) + Send + 'static,
) -> std::result::Result<T, tokio::task::JoinError> {
    let queued_at = Instant::now();
    withdrawable(work, move || record(queued_at.elapsed().as_secs_f64())).await
}

pub(super) async fn on_pool_unrecorded<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> std::result::Result<T, tokio::task::JoinError> {
    withdrawable(work, || {}).await
}

async fn withdrawable<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
    first: impl FnOnce() + Send + 'static,
) -> std::result::Result<T, tokio::task::JoinError> {
    let queued = Arc::new(Mutex::new(Some(work)));
    let mut withdrawn_at_drop = Withdraw(Some(Arc::clone(&queued)));
    let done = tokio::task::spawn_blocking(move || {
        first();
        // The lock is released before the work runs.
        let work = queued.lock().take();
        work.map(|work| work())
    })
    .await;
    withdrawn_at_drop.0 = None;
    match done {
        Ok(Some(value)) => Ok(value),
        // Only the drop of this future empties the cell, and a dropped future
        // reads no result, so no caller is answered here.
        Ok(None) => cancelled().await,
        Err(error) => Err(error),
    }
}

struct Withdraw<W>(Option<Arc<Mutex<Option<W>>>>);

impl<W> Drop for Withdraw<W> {
    fn drop(&mut self) {
        if let Some(queued) = self.0.take() {
            // Taken under the lock, freed behind it.
            let _work = queued.lock().take();
        }
    }
}

async fn cancelled<T: Send + 'static>() -> std::result::Result<T, tokio::task::JoinError> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the task is aborted and awaited on the spot: nothing outlives this call"
    )]
    let never_run = tokio::spawn(std::future::pending::<T>());
    never_run.abort();
    never_run.await
}

/// TODO: consider making the thread pool size configurable.
async fn preprocess_batch(
    media: &MediaBatch,
    ctx: &PlanContext<'_>,
    video_memory: Option<&VideoMemoryReservation>,
) -> Result<PreprocessedEncoderInputs> {
    let vision_processors = ctx.vision_processors.clone();
    let media_for_preprocess = media.clone(); // cheap Arc refcount bumps
    let video_layouts = ctx
        .spec
        .encoder_field_layouts_for(Modality::Video)
        .model_specific;
    let audio_processor = if media.modality() == Modality::Audio {
        Some(ctx.model_config.audio_processor(ctx.spec)?)
    } else {
        None
    };
    let image_wire_dtype = ctx.image_wire_dtype;
    let video_memory = video_memory.cloned();

    on_pool(ctx.model_id, move || match media_for_preprocess {
        MediaBatch::Images(images) => {
            preprocess_image_frames(&images, &vision_processors, image_wire_dtype)
        }
        MediaBatch::Videos(videos) => {
            let processor = vision_processors.video()?;

            // `collect` keeps request order, which the concat relies on.
            let parts = videos
                .par_iter()
                .map(|video| {
                    with_video_memory_reservation(video_memory.clone(), || {
                        preprocess_clip(processor.as_ref(), video)
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            PreprocessedEncoderInputs::concat(parts, &video_layouts)
                .map_err(|e| anyhow::anyhow!("Video batch assembly failed: {e}"))
        }
        MediaBatch::Audios(audios) => {
            let processor = audio_processor
                .ok_or_else(|| anyhow::anyhow!("Model did not provide an audio processor"))?;
            processor
                .preprocess(&audios)
                .map_err(|e| PreprocessingError::new("Audio preprocessing failed", e).into())
        }
    })
    .await
    .map_err(|e| anyhow::Error::new(e).context("Preprocessing task panicked"))?
}

fn preprocess_clip(
    processor: &dyn VisionPreProcessor,
    video: &VideoClip,
) -> Result<PreprocessedEncoderInputs> {
    let clip = video_clip_options(video);

    if !video.frames().is_empty() {
        return processor
            .preprocess_video(video.frames(), &clip)
            .map_err(video_preprocessing_error);
    }

    if let Some(rgb_video) = video.rgb_video() {
        let sampling = video.sampling();
        match rgb_video.frame_refs() {
            Ok(refs) => match processor.preprocess_video_rgb_sampled(&refs, &clip, sampling) {
                Ok(preprocessed) => return Ok(preprocessed),
                // The frame path reads the same sizes through the same plan:
                // it would refuse the same shape or ask for the same output
                // again.
                Err(
                    error @ (TransformError::ShapeError(_)
                    | TransformError::ReserveRefused(_)
                    | TransformError::CpuBudgetExhausted(_)),
                ) => {
                    return Err(video_preprocessing_error(error));
                }
                Err(error) => {
                    warn!(
                        error = %error,
                        "RGB video preprocessing fast path failed; falling back to materialized frames"
                    );
                }
            },
            Err(error) => {
                warn!(
                    error = %error,
                    "RGB video frame refs are invalid; falling back to materialized frames"
                );
            }
        }
    }

    let frames = video
        .materialized_frames()
        .map_err(|e| anyhow::anyhow!("Video frame materialization failed: {e}"))?;
    processor
        .preprocess_video(&frames, &clip)
        .map_err(video_preprocessing_error)
}

fn video_preprocessing_error(error: TransformError) -> anyhow::Error {
    if matches!(error, TransformError::CpuBudgetExhausted(_)) {
        error.into()
    } else {
        PreprocessingError::new("Video preprocessing failed", error).into()
    }
}

fn video_clip_options(video: &VideoClip) -> VideoClipOptions {
    VideoClipOptions {
        sample_fps: video.sample_fps(),
        max_long_side_pixel: video.max_long_side_pixel(),
    }
}

pub(super) fn preprocessor_config_for(
    model_config: &MultimodalModelConfig,
    modality: Modality,
) -> &PreProcessorConfig {
    match modality {
        Modality::Video => model_config
            .video_preprocessor_config
            .as_ref()
            .unwrap_or(&model_config.preprocessor_config),
        _ => &model_config.preprocessor_config,
    }
}

fn clip_frame_count(clip: &VideoClip) -> usize {
    if clip.frames().is_empty() {
        clip.rgb_video()
            .map_or(0, |rgb_video| rgb_video.frames.len())
    } else {
        clip.frames().len()
    }
}

fn media_item_infos(media: &MediaBatch) -> Vec<MediaItemInfo> {
    match media {
        MediaBatch::Videos(videos) => videos
            .iter()
            .map(|clip| MediaItemInfo {
                video_sampling: clip.sampling().cloned(),
                video_sample_fps: Some(clip.sample_fps())
                    .filter(|fps| fps.is_finite() && *fps > 0.0),
                video_frame_count: Some(clip_frame_count(clip)).filter(|&count| count > 0),
            })
            .collect(),
        MediaBatch::Images(_) | MediaBatch::Audios(_) => {
            vec![MediaItemInfo::default(); media.len()]
        }
    }
}

/// A managed request keeps its budget until already-started blocking work has drained.
async fn collect_started_images<T>(
    tasks: Vec<impl std::future::Future<Output = Result<T>>>,
) -> Result<Vec<T>> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut parts = Vec::with_capacity(tasks.len());
    let failed = AtomicBool::new(false);
    let mut tasks = tasks.into_iter().map(|task| {
        let failed = &failed;
        async move {
            if failed.load(Ordering::Relaxed) {
                return None;
            }
            Some(task.await)
        }
    });
    let mut running: futures::stream::FuturesOrdered<_> = tasks.by_ref().take(4).collect();
    while let Some(Some(result)) = running.next().await {
        match result {
            Ok(part) => parts.push(part),
            Err(error) => {
                failed.store(true, Ordering::Relaxed);
                while running.next().await.is_some() {}
                return Err(error);
            }
        }
        if let Some(task) = tasks.next() {
            running.push_back(task);
        }
    }
    Ok(parts)
}

async fn preprocess_image_cached(
    cache: Arc<PixelCache>,
    image: Arc<ImageFrame>,
    vision_processors: Arc<VisionProcessors>,
    model_id: String,
    fingerprint: u64,
    image_wire_dtype: Option<EncoderDtype>,
) -> Result<Arc<CachedPreprocessedItem>> {
    let key = PixelCacheKey {
        image_hash: image.hash.clone(),
        config_fingerprint: fingerprint,
    };
    if let Some(cached) = cache.get(&key) {
        Metrics::record_mm_pixel_cache_lookup(&model_id, true);
        return Ok(cached);
    }
    Metrics::record_mm_pixel_cache_lookup(&model_id, false);

    let mut preprocessed = preprocess_image_batch(
        &model_id,
        vision_processors,
        std::slice::from_ref(&image),
        image_wire_dtype,
    )
    .await?;
    // A full-budget allocation leaves no room for its cache entry, so it stays owned.
    preprocessed
        .encoder_input
        .share_wire(cache.max_bytes().saturating_sub(1));
    let cached = Arc::new(CachedPreprocessedItem { preprocessed });
    cache.insert(key, cached.clone());
    Ok(cached)
}

fn shrink_to_fit<T: Clone + Default>(array: &mut ArrayD<T>) -> Result<()> {
    if !array.is_standard_layout() {
        *array = array.as_standard_layout().into_owned();
        return Ok(());
    }
    let (shape, len) = (array.raw_dim(), array.len());
    let (mut values, start) = mem::take(array).into_raw_vec_and_offset();
    let start = start.unwrap_or(0);
    values.truncate(start + len);
    values.drain(..start);
    values.shrink_to_fit();
    *array = ArrayD::from_shape_vec(shape, values)?;
    Ok(())
}

/// The per-image cache charges vectors and arrays by length, and shared wire backing by capacity.
async fn preprocess_image_batch(
    model_id: &str,
    vision_processors: Arc<VisionProcessors>,
    images: &[Arc<ImageFrame>],
    image_wire_dtype: Option<EncoderDtype>,
) -> Result<PreprocessedEncoderInputs> {
    let images = images.to_vec();
    on_pool(model_id, move || -> Result<_> {
        let decoded: Vec<&image::DynamicImage> = images
            .iter()
            .map(|frame| {
                frame
                    .image()
                    .map_err(llm_multimodal::MultiModalError::Media)
            })
            .collect::<Result<_, _>>()?;
        let processor = vision_processors.image()?;
        let mut preprocessed = preprocess_images(processor.as_ref(), &decoded, image_wire_dtype)?;
        match &mut preprocessed.encoder_input {
            EncoderInput::Wire { bytes, shape, .. } => {
                bytes.shrink_to_fit();
                shape.shrink_to_fit();
            }
            EncoderInput::F32(array) => shrink_to_fit(array)?,
            EncoderInput::U8 { patches, .. } => shrink_to_fit(patches)?,
            EncoderInput::SharedWire { shape, .. } => shape.shrink_to_fit(),
        }
        preprocessed.feature_token_counts.shrink_to_fit();
        preprocessed.item_sizes.shrink_to_fit();
        for value in preprocessed.model_specific.values_mut() {
            match value {
                ModelSpecificValue::Tensor { data, shape } => {
                    data.shrink_to_fit();
                    shape.shrink_to_fit();
                }
                ModelSpecificValue::IntTensor { data, shape } => {
                    data.shrink_to_fit();
                    shape.shrink_to_fit();
                }
                ModelSpecificValue::UintTensor { data, shape } => {
                    data.shrink_to_fit();
                    shape.shrink_to_fit();
                }
                ModelSpecificValue::IntVec(values) => values.shrink_to_fit(),
                ModelSpecificValue::UintVec(values) => values.shrink_to_fit(),
                ModelSpecificValue::FloatVec(values) => values.shrink_to_fit(),
                ModelSpecificValue::TupleVec(values) => values.shrink_to_fit(),
                ModelSpecificValue::Int(_)
                | ModelSpecificValue::Float(_)
                | ModelSpecificValue::Bool(_) => {}
            }
        }
        Ok(preprocessed)
    })
    .await
    .map_err(|e| anyhow::Error::new(e).context("Preprocessing task panicked"))?
}

fn preprocess_image_frames(
    images: &[Arc<ImageFrame>],
    vision_processors: &VisionProcessors,
    image_wire_dtype: Option<EncoderDtype>,
) -> Result<PreprocessedEncoderInputs> {
    ImageFrame::decode_all(images).map_err(llm_multimodal::MultiModalError::Media)?;
    let processor = vision_processors.image()?;
    let decoded: Vec<&image::DynamicImage> = images
        .iter()
        .map(|frame| {
            frame
                .image()
                .map_err(llm_multimodal::MultiModalError::Media)
        })
        .collect::<Result<_, _>>()?;
    preprocess_images(processor.as_ref(), &decoded, image_wire_dtype)
}

fn preprocess_images(
    processor: &dyn VisionPreProcessor,
    images: &[&image::DynamicImage],
    wire_dtype: Option<EncoderDtype>,
) -> Result<PreprocessedEncoderInputs> {
    wire_dtype
        .and_then(|dtype| processor.preprocess_wire(images, dtype))
        .unwrap_or_else(|| processor.preprocess(images))
        .map_err(|e| PreprocessingError::new("Image preprocessing failed", e).into())
}

struct ModalityExpansion<'a> {
    modality: Modality,
    search_token_id: Option<u32>,
    placeholder_token_id: Option<u32>,
    replacements: &'a [PromptReplacement],
}

#[derive(Debug)]
struct ExpandedMultimodalTokens {
    token_ids: Vec<u32>,
    bindings: Vec<Vec<PromptBinding>>,
}

fn expand_tokens_for_modalities(
    token_ids: &[u32],
    expansions: &[ModalityExpansion<'_>],
) -> Result<ExpandedMultimodalTokens> {
    let mut anchors: Vec<(u32, usize)> = Vec::with_capacity(expansions.len());
    for (idx, expansion) in expansions.iter().enumerate() {
        let Some(anchor_id) = expansion.search_token_id else {
            anyhow::ensure!(
                expansion.replacements.is_empty(),
                "Could not resolve prompt anchor token ID for {} ({} replacements)",
                expansion.modality,
                expansion.replacements.len()
            );
            continue;
        };
        if let Some(&(_, previous_idx)) = anchors.iter().find(|(anchor, _)| *anchor == anchor_id) {
            return Err(anyhow::anyhow!(
                "Prompt anchor token ID {anchor_id} is shared by {} and {}; anchors must be unique",
                expansions[previous_idx].modality,
                expansion.modality
            ));
        }
        anchors.push((anchor_id, idx));
        for (item_index, replacement) in expansion.replacements.iter().enumerate() {
            anyhow::ensure!(
                replacement.modality == expansion.modality,
                "Prompt replacement {item_index} has modality {}, expected {}",
                replacement.modality,
                expansion.modality
            );
            anyhow::ensure!(
                !replacement.tokens.is_empty(),
                "Prompt replacement {item_index} for {} is empty",
                expansion.modality
            );
        }
    }

    let mut expanded = Vec::with_capacity(token_ids.len());
    let mut bindings = vec![Vec::new(); expansions.len()];
    let mut replacement_indices = vec![0usize; expansions.len()];
    let mut prompt_ordinal = 0usize;

    for (prompt_offset, &token) in token_ids.iter().enumerate() {
        if let Some(&(_, idx)) = anchors.iter().find(|(anchor, _)| *anchor == token) {
            let expansion = &expansions[idx];
            let item_index = replacement_indices[idx];
            let replacement = expansion.replacements.get(item_index).ok_or_else(|| {
                anyhow::anyhow!(
                    "Extra prompt anchor for {} at input token offset {prompt_offset}: expected {} anchors",
                    expansion.modality,
                    expansion.replacements.len()
                )
            })?;
            let replacement_tokens = replacement
                .tokens
                .iter()
                .enumerate()
                .map(|(replacement_offset, &token)| {
                    u32::try_from(token).map_err(|_| {
                        anyhow::anyhow!(
                            "Invalid negative token ID {token} in {} replacement {item_index} at offset {replacement_offset}",
                            expansion.modality
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let offset = expanded.len();
            let length = replacement_tokens.len();
            let patches = if let Some(feature_ranges) = &replacement.feature_ranges {
                explicit_feature_ranges(offset, length, feature_ranges).with_context(|| {
                    format!(
                        "Invalid explicit feature ranges in {} replacement {item_index}",
                        expansion.modality
                    )
                })?
            } else {
                patch_ranges(offset, &replacement_tokens, expansion.placeholder_token_id)
            };
            expanded.extend(replacement_tokens);
            let prefix = replacement.structural_prefix.min(offset);
            bindings[idx].push(PromptBinding {
                item_index,
                prompt_ordinal,
                structural: PlaceholderRange {
                    offset: offset - prefix,
                    length: length + prefix,
                },
                patches,
            });
            prompt_ordinal = prompt_ordinal
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Prompt binding ordinal overflow"))?;
            replacement_indices[idx] += 1;
        } else {
            expanded.push(token);
        }
    }

    for (idx, expansion) in expansions.iter().enumerate() {
        anyhow::ensure!(
            replacement_indices[idx] == expansion.replacements.len(),
            "Missing prompt anchors for {}: expected {}, found {}",
            expansion.modality,
            expansion.replacements.len(),
            replacement_indices[idx]
        );
    }

    Ok(ExpandedMultimodalTokens {
        token_ids: expanded,
        bindings,
    })
}

fn patch_ranges(
    offset: usize,
    replacement_tokens: &[u32],
    placeholder_token_id: Option<u32>,
) -> Vec<PlaceholderRange> {
    let Some(placeholder_id) = placeholder_token_id else {
        return Vec::new();
    };

    let mut ranges = Vec::new();
    let mut run_start: Option<usize> = None;
    for (i, &token) in replacement_tokens.iter().enumerate() {
        let pos = offset + i;
        if token == placeholder_id {
            if run_start.is_none() {
                run_start = Some(pos);
            }
        } else if let Some(start) = run_start.take() {
            ranges.push(PlaceholderRange {
                offset: start,
                length: pos - start,
            });
        }
    }
    if let Some(start) = run_start {
        let end = offset + replacement_tokens.len();
        ranges.push(PlaceholderRange {
            offset: start,
            length: end - start,
        });
    }
    ranges
}

fn explicit_feature_ranges(
    replacement_offset: usize,
    replacement_length: usize,
    relative_ranges: &[PlaceholderRange],
) -> Result<Vec<PlaceholderRange>> {
    anyhow::ensure!(
        !relative_ranges.is_empty(),
        "explicit feature ranges must not be empty"
    );
    let mut absolute_ranges = Vec::with_capacity(relative_ranges.len());
    let mut previous_end = 0usize;
    for (index, range) in relative_ranges.iter().enumerate() {
        anyhow::ensure!(range.length > 0, "feature range {index} has zero length");
        let relative_end = range
            .offset
            .checked_add(range.length)
            .ok_or_else(|| anyhow::anyhow!("feature range {index} overflows usize"))?;
        anyhow::ensure!(
            relative_end <= replacement_length,
            "feature range {index} ({}, {}) exceeds replacement length {replacement_length}",
            range.offset,
            range.length
        );
        anyhow::ensure!(
            index == 0 || range.offset >= previous_end,
            "feature range {index} overlaps or is out of order"
        );
        absolute_ranges.push(PlaceholderRange {
            offset: replacement_offset
                .checked_add(range.offset)
                .ok_or_else(|| {
                    anyhow::anyhow!("feature range {index} absolute offset overflows")
                })?,
            length: range.length,
        });
        previous_end = relative_end;
    }
    Ok(absolute_ranges)
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/process/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/process/image_cache_tests.rs"]
mod image_cache_tests;
