//! Canonical multimodal request planning shared by protocol adapters, rendering, and preprocessing.

use std::{collections::HashMap, fmt, num::NonZeroU16, sync::Arc};

use anyhow::Result;
use llm_multimodal::{
    registry::{modality_limit_override, ModelRegistryError},
    EncoderInputFormat, FetchSourceKind, MediaContentPart, MediaPartOrder, Modality, ModelMetadata,
};
use llm_tokenizer::{traits::PromptEncoding, TokenizerTrait};
use openai_protocol::worker::MmProcessingMode;

use super::{
    config::{MultimodalComponents, MultimodalModelConfig},
    item_limits::{check_item_counts, effective_item_limits, limit_numbers, EngineItemLimit},
    RegistryTokenizer,
};

/// The sixteen-bit fields keep the plan small: a larger plan is moved by a block copy call on every
/// request.
#[derive(Debug, Clone)]
pub(crate) struct MediaPlan {
    parts: Vec<MediaContentPart>,
    modalities: Vec<Modality>,
    counts: HashMap<Modality, usize>,
    request_video_fps: Option<f64>,
    request_video_frames: Option<NonZeroU16>,
    request_long_sides: (Option<NonZeroU16>, Option<NonZeroU16>),
    language_model_reads_grids: bool,
}

/// `language_model_reads_grids` defaults to `true` so a plan no spec answered for keeps the refusal
/// of a language-model-only decode worker.
impl Default for MediaPlan {
    fn default() -> Self {
        Self {
            parts: Vec::new(),
            modalities: Vec::new(),
            counts: HashMap::new(),
            request_video_fps: None,
            request_video_frames: None,
            request_long_sides: (None, None),
            language_model_reads_grids: true,
        }
    }
}

impl MediaPlan {
    pub(crate) fn new(parts: impl IntoIterator<Item = MediaContentPart>) -> Self {
        let mut plan = Self::default();
        for part in parts {
            let modality = match &part {
                MediaContentPart::ImageUrl { .. }
                | MediaContentPart::ImageBase64 { .. }
                | MediaContentPart::ImageData { .. } => Some(Modality::Image),
                MediaContentPart::ImageEmbeds { .. } => Some(Modality::ImageEmbeds),
                MediaContentPart::AudioUrl { .. }
                | MediaContentPart::AudioBase64 { .. }
                | MediaContentPart::AudioData { .. } => Some(Modality::Audio),
                MediaContentPart::VideoUrl { .. } | MediaContentPart::VideoData { .. } => {
                    Some(Modality::Video)
                }
                MediaContentPart::Text { .. } => None,
            };

            let Some(modality) = modality else {
                continue;
            };
            if !plan.modalities.contains(&modality) {
                plan.modalities.push(modality);
            }
            *plan.counts.entry(modality).or_default() += 1;
            plan.parts.push(part);
        }
        plan
    }

    /// A cap that sixteen bits do not hold is none.
    pub(crate) fn with_request_words(
        mut self,
        clips: impl FnOnce() -> (Option<f64>, Option<NonZeroU16>),
        caps: impl FnOnce() -> (Option<u32>, Option<u32>),
    ) -> Self {
        let (mut image, mut video) = (false, false);
        for modality in &self.modalities {
            match modality {
                Modality::Image => image = true,
                Modality::Video => video = true,
                Modality::ImageEmbeds | Modality::Audio => {}
            }
        }
        if video {
            (self.request_video_fps, self.request_video_frames) = clips();
        }
        if image || video {
            let held = |cap: Option<u32>| NonZeroU16::new(u16::try_from(cap?).ok()?);
            let (image, video) = caps();
            self.request_long_sides = (held(image), held(video));
        }
        self
    }

    pub(crate) fn request_video_fps(&self) -> Option<f64> {
        self.request_video_fps
            .filter(|fps| llm_multimodal::sample_fps_in_range(*fps))
    }

    /// The stated rate whatever its size: the engine's default video loader holds a rate to no
    /// range.
    pub(crate) fn stated_video_fps(&self) -> Option<f64> {
        self.request_video_fps
    }

    pub(crate) fn request_video_frames(&self) -> Option<usize> {
        self.request_video_frames
            .map(|count| usize::from(count.get()))
    }

    pub(crate) fn source_counts(&self, modality: Modality) -> [(&'static str, usize); 3] {
        let mut counts = [
            (FetchSourceKind::Url.as_str(), 0),
            (FetchSourceKind::DataUrl.as_str(), 0),
            (FetchSourceKind::InlineBytes.as_str(), 0),
        ];
        for part in &self.parts {
            let (of, source) = match part {
                MediaContentPart::ImageUrl { url, .. } => (Modality::Image, url_source(url)),
                MediaContentPart::ImageBase64 { .. } => (Modality::Image, BASE64_SOURCE),
                MediaContentPart::ImageData { .. } => (Modality::Image, 2),
                MediaContentPart::ImageEmbeds { .. } => (Modality::ImageEmbeds, 2),
                MediaContentPart::AudioUrl { url, .. } => (Modality::Audio, url_source(url)),
                MediaContentPart::AudioBase64 { .. } => (Modality::Audio, BASE64_SOURCE),
                MediaContentPart::AudioData { .. } => (Modality::Audio, 2),
                MediaContentPart::VideoUrl { url, .. } => (Modality::Video, url_source(url)),
                MediaContentPart::VideoData { .. } => (Modality::Video, 2),
                MediaContentPart::Text { .. } => continue,
            };
            if of == modality {
                counts[source].1 += 1;
            }
        }
        counts
    }

    pub(crate) fn source_class(&self) -> &'static str {
        let (mut inline, mut remote) = (0, 0);
        for &modality in self.modalities() {
            // The sources in the order `source_counts` writes them.
            let [(_, url), (_, data_url), (_, bytes)] = self.source_counts(modality);
            remote += url;
            inline += data_url + bytes;
        }
        match (inline > 0, remote > 0) {
            (false, false) => "none",
            (true, false) => "inline",
            (false, true) => "remote",
            (true, true) => "hybrid",
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    pub(crate) fn modalities(&self) -> &[Modality] {
        &self.modalities
    }

    pub(crate) fn count(&self, modality: Modality) -> usize {
        self.counts.get(&modality).copied().unwrap_or_default()
    }

    /// Where `sized_by_cap`, explicit `"auto"` / `"default"` detail counts as unset; precedence:
    /// `part.max_long_side_pixel > part.detail (low/high) > request_long_sides > default`.
    pub(crate) fn into_parts(mut self, sized_by_cap: bool) -> Vec<MediaContentPart> {
        let wide = |cap: Option<NonZeroU16>| cap.map(|cap| u32::from(cap.get()));
        let (image, video) = (
            wide(self.request_long_sides.0),
            wide(self.request_long_sides.1),
        );
        if sized_by_cap && (image.is_some() || video.is_some()) {
            for part in &mut self.parts {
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
                    } if !matches!(
                        detail,
                        Some(llm_multimodal::ImageDetail::Low | llm_multimodal::ImageDetail::High)
                    ) =>
                    {
                        *max_long_side_pixel = max_long_side_pixel.or(image);
                    }
                    MediaContentPart::VideoUrl {
                        detail,
                        max_long_side_pixel,
                        ..
                    } if !matches!(
                        detail,
                        Some(llm_multimodal::ImageDetail::Low | llm_multimodal::ImageDetail::High)
                    ) =>
                    {
                        *max_long_side_pixel = max_long_side_pixel.or(video);
                    }
                    _ => {}
                }
            }
        }
        self.parts
    }

    pub(crate) fn parts(&self) -> &[MediaContentPart] {
        &self.parts
    }

    pub(crate) fn clear_detail(&mut self) {
        for part in &mut self.parts {
            match part {
                MediaContentPart::ImageUrl { detail, .. }
                | MediaContentPart::ImageBase64 { detail, .. }
                | MediaContentPart::VideoUrl { detail, .. } => {
                    *detail = None;
                }
                _ => {}
            }
        }
    }

    pub(crate) fn set_language_model_reads_grids(&mut self, reads: bool) {
        self.language_model_reads_grids = reads;
    }

    pub(crate) fn language_model_reads_grids(&self) -> bool {
        self.language_model_reads_grids
    }

    pub(crate) fn is_forwardable(&self) -> bool {
        self.parts.iter().all(|part| {
            matches!(
                part,
                MediaContentPart::ImageUrl {
                    max_long_side_pixel: None,
                    ..
                } | MediaContentPart::ImageBase64 {
                    max_long_side_pixel: None,
                    ..
                } | MediaContentPart::AudioUrl { .. }
                    | MediaContentPart::AudioBase64 { .. }
                    | MediaContentPart::VideoUrl {
                        fps: None,
                        max_long_side_pixel: None,
                        ..
                    }
            )
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PlaceholderTokens {
    tokens: HashMap<Modality, String>,
    worker_expandable: HashMap<Modality, bool>,
    rendered_markers: Vec<(String, String)>,
    /// No registry spec matched: the worker's engine owns the placeholders, their expansion and the
    /// per-prompt limits.
    worker_only: bool,
    language_model_reads_grids: bool,
    resizes_source_images: bool,
    resizes_low_detail_images: bool,
}

impl Default for PlaceholderTokens {
    fn default() -> Self {
        Self {
            tokens: HashMap::new(),
            worker_expandable: HashMap::new(),
            rendered_markers: Vec::new(),
            worker_only: false,
            language_model_reads_grids: true,
            resizes_source_images: false,
            resizes_low_detail_images: false,
        }
    }
}

impl PlaceholderTokens {
    pub(crate) fn worker_only() -> Self {
        Self {
            worker_only: true,
            ..Self::default()
        }
    }

    pub(crate) fn is_worker_only(&self) -> bool {
        self.worker_only
    }

    pub(crate) fn insert(&mut self, modality: Modality, token: String) {
        self.tokens.insert(modality, token);
    }

    pub(crate) fn get(&self, modality: Modality) -> Option<&str> {
        self.tokens.get(&modality).map(String::as_str)
    }

    pub(crate) fn add_rendered_marker(&mut self, marker: String, anchor: String) {
        self.rendered_markers.push((marker, anchor));
    }

    pub(crate) fn set_worker_expandable(&mut self, modality: Modality, expandable: bool) {
        self.worker_expandable.insert(modality, expandable);
    }

    pub(crate) fn set_language_model_reads_grids(&mut self, reads: bool) {
        self.language_model_reads_grids = reads;
    }

    /// An M-RoPE model (the Qwen-VL family) computes positions from the grids; a disaggregated
    /// decode side stripped of them would mis-rotate every generated token.
    pub(crate) fn language_model_reads_grids(&self) -> bool {
        self.language_model_reads_grids
    }

    pub(crate) fn set_resizes_source_images(&mut self, resizes: bool) {
        self.resizes_source_images = resizes;
    }

    pub(crate) fn resizes_source_images(&self) -> bool {
        self.resizes_source_images
    }

    pub(crate) fn set_resizes_low_detail_images(&mut self, resizes: bool) {
        self.resizes_low_detail_images = resizes;
    }

    pub(crate) fn resizes_low_detail_images(&self) -> bool {
        self.resizes_low_detail_images
    }

    pub(crate) fn worker_expandable(&self, modality: Modality) -> bool {
        self.worker_only
            || self
                .worker_expandable
                .get(&modality)
                .copied()
                .unwrap_or(false)
    }
}

/// The request is held to the engine's limits here, before any fetch, as the engine's own front end
/// would; it never sees the precomputed inputs the router sends.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent input of the one lookup"
)]
pub(crate) async fn prepare_placeholder_tokens(
    plan: &MediaPlan,
    model_id: &str,
    tokenizer: &dyn TokenizerTrait,
    components: &MultimodalComponents,
    tokenizer_id: &str,
    tokenizer_source: &str,
    engine_limits: &HashMap<Modality, EngineItemLimit>,
    reads_format: impl Fn(EncoderInputFormat) -> bool,
) -> Result<(PlaceholderTokens, Arc<MultimodalModelConfig>)> {
    prepare_placeholder_tokens_with_env(
        plan,
        model_id,
        tokenizer,
        components,
        tokenizer_id,
        tokenizer_source,
        engine_limits,
        reads_format,
        modality_limit_override,
    )
    .await
}

#[derive(Debug)]
pub(crate) struct RequestRefusal(String);

impl RequestRefusal {
    pub(crate) fn is(error: &anyhow::Error) -> bool {
        error.chain().any(|cause| cause.is::<Self>())
    }

    fn of_registry(error: &ModelRegistryError, message: String) -> anyhow::Error {
        if matches!(
            error,
            ModelRegistryError::UnsupportedModality { .. }
                | ModelRegistryError::ModalityLimitExceeded { .. }
        ) {
            Self(message).into()
        } else {
            DeploymentFault(message).into()
        }
    }
}

impl fmt::Display for RequestRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RequestRefusal {}

#[derive(Debug)]
pub(crate) struct DeploymentFault(pub(crate) String);

impl DeploymentFault {
    pub(crate) fn is(error: &anyhow::Error) -> bool {
        error.downcast_ref::<Self>().is_some()
    }
}

impl fmt::Display for DeploymentFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DeploymentFault {}

/// `prepare_placeholder_tokens` with the deployment-wide limit override (the
/// `SMG_*_MAX_COUNT` variables, read once per process) passed in: a test
/// passes `|_| None` and holds the spec default under test whatever the shell
/// it runs in exports.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent input of the one lookup"
)]
async fn prepare_placeholder_tokens_with_env(
    plan: &MediaPlan,
    model_id: &str,
    tokenizer: &dyn TokenizerTrait,
    components: &MultimodalComponents,
    tokenizer_id: &str,
    tokenizer_source: &str,
    engine_limits: &HashMap<Modality, EngineItemLimit>,
    reads_format: impl Fn(EncoderInputFormat) -> bool,
    env_override: impl Fn(Modality) -> Option<usize>,
) -> Result<(PlaceholderTokens, Arc<MultimodalModelConfig>)> {
    anyhow::ensure!(!plan.is_empty(), "multimodal media plan is empty");
    let model_config = components
        .config_registry
        .get_or_load(tokenizer_id, tokenizer_source)
        .await?;
    let registry_tokenizer = RegistryTokenizer(tokenizer);
    let metadata = ModelMetadata {
        model_id,
        tokenizer: &registry_tokenizer,
        config: &model_config.config,
    };
    let Some(spec) = components
        .model_registry
        .lookup(&metadata)
        .filter(|spec| reads_format(spec.encoder_input_format()))
    else {
        anyhow::ensure!(
            components.processing != MmProcessingMode::Router,
            RequestRefusal(format!(
                "multimodal not supported for model: {model_id} on the router (no media spec \
                 for its family); a vLLM worker with --mm-processor inprocess|redis processes \
                 its media itself under --mm-processing worker"
            ))
        );
        return Ok((PlaceholderTokens::worker_only(), model_config));
    };
    // Reject request overrides before the media connector can resize pixels.
    if spec.name() == "inkling2" {
        anyhow::ensure!(
            !plan.parts.iter().any(|part| matches!(
                part,
                MediaContentPart::ImageUrl {
                    max_long_side_pixel: Some(_),
                    ..
                }
            )),
            RequestRefusal(
                "Inkling2 requires original image dimensions. max_long_side_pixel is unsupported"
                    .to_string()
            )
        );
    }
    let spec_limits = spec.modality_limits(&metadata).map_err(|error| {
        DeploymentFault(format!(
            "reading the {} spec's media limits: {error}",
            spec.name()
        ))
    })?;
    let limits = effective_item_limits(
        &spec_limits,
        engine_limits,
        &components.modality_limit_overrides,
        env_override,
    );
    check_item_counts(plan, &limits).map_err(RequestRefusal)?;
    let requested = plan
        .modalities()
        .iter()
        .map(|&modality| (modality, plan.count(modality)))
        .collect::<Vec<_>>();
    spec.validate_media_request_with_limits(&metadata, &requested, &limit_numbers(&limits))
        .map_err(|error| {
            RequestRefusal::of_registry(
                &error,
                format!("invalid media request for model {}: {error}", spec.name()),
            )
        })?;
    let mut placeholders = PlaceholderTokens::default();
    placeholders.set_language_model_reads_grids(spec.language_model_reads_grids());
    placeholders.set_resizes_source_images(spec.resizes_source_images());
    placeholders.set_resizes_low_detail_images(spec.low_detail_image_long_side().is_some());
    for &modality in plan.modalities() {
        let token = spec
            .placeholder_token_for(&metadata, modality)
            // The validation above has accepted the modality, so a failure
            // here is about the spec or the model's files, never the request.
            .map_err(|error| {
                DeploymentFault(format!(
                    "model {} supports {modality} but its placeholder token could not be resolved: {error}",
                    spec.name()
                ))
            })?;
        anyhow::ensure!(
            tokenizer.token_to_id(&token).is_some(),
            DeploymentFault(format!(
                "{modality} placeholder token '{token}' is missing from the tokenizer vocabulary"
            ))
        );
        if let Some(marker) = spec.rendered_marker_for(modality) {
            placeholders.add_rendered_marker(marker.to_string(), token.clone());
        }
        placeholders.insert(modality, token);
        placeholders.set_worker_expandable(modality, spec.worker_expandable(modality));
    }

    Ok((placeholders, model_config))
}

pub(crate) fn resolve_media_part_order(
    model_id: &str,
    tokenizer: &dyn TokenizerTrait,
    components: &MultimodalComponents,
    model_config: &MultimodalModelConfig,
) -> MediaPartOrder {
    let registry_tokenizer = RegistryTokenizer(tokenizer);
    let metadata = ModelMetadata {
        model_id,
        tokenizer: &registry_tokenizer,
        config: &model_config.config,
    };
    components
        .model_registry
        .lookup(&metadata)
        .map(|spec| spec.media_part_order())
        .unwrap_or(MediaPartOrder::MediaFirst)
}

pub(crate) fn anchor_rendered_markers(
    placeholders: Option<&PlaceholderTokens>,
    encoding: &PromptEncoding,
    text: String,
) -> String {
    match (placeholders, encoding) {
        (Some(placeholders), PromptEncoding::FromText) => placeholders
            .rendered_markers
            .iter()
            .fold(text, |text, (marker, anchor)| text.replace(marker, anchor)),
        _ => text,
    }
}

pub(crate) fn validate_rendered_media_anchors(
    plan: &MediaPlan,
    placeholders: &PlaceholderTokens,
    tokenizer: &dyn TokenizerTrait,
    token_ids: &[u32],
) -> Result<()> {
    if placeholders.is_worker_only() {
        // No spec, no anchors of the router's own: the worker's engine checks
        // its placeholders against the media it fetches, as its own server does.
        return Ok(());
    }
    for &modality in plan.modalities() {
        let token = placeholders
            .get(modality)
            .ok_or_else(|| anyhow::anyhow!("missing resolved {modality} placeholder token"))?;
        let token_id = tokenizer.token_to_id(token).ok_or_else(|| {
            anyhow::anyhow!(
                "{modality} placeholder token '{token}' is missing from the tokenizer vocabulary"
            )
        })?;
        let expected = plan.count(modality);
        let actual = token_ids
            .iter()
            .filter(|&&candidate| candidate == token_id)
            .count();
        anyhow::ensure!(
            actual == expected,
            "rendered {modality} anchor count mismatch: expected {expected}, found {actual}; verify the chat template contract and escape literal media anchors in user text"
        );
    }
    Ok(())
}

fn url_source(url: &str) -> usize {
    usize::from(FetchSourceKind::of_url(url) == FetchSourceKind::DataUrl)
}

const BASE64_SOURCE: usize = 1;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/plan/tests.rs"]
pub(crate) mod tests;
