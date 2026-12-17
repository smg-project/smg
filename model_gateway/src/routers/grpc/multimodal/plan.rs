//! Canonical multimodal request planning shared by protocol adapters, rendering,
//! and preprocessing.

use std::{collections::HashMap, fmt, num::NonZeroU16};

use anyhow::Result;
use llm_multimodal::{
    registry::{modality_limit_override, ModelRegistryError},
    EncoderInputFormat, FetchSourceKind, MediaContentPart, MediaPartOrder, Modality, ModelMetadata,
};
use llm_tokenizer::{traits::PromptEncoding, TokenizerTrait};
use openai_protocol::worker::MmProcessingMode;

use super::{
    config::MultimodalComponents,
    item_limits::{check_item_counts, effective_item_limits, limit_numbers, EngineItemLimit},
    RegistryTokenizer,
};

/// Ordered media extracted from an API request: the single hand-off between protocol-specific
/// parsing and the shared multimodal pipeline. Text stays in the message representation the chat
/// template uses; media is kept here in authored order for fetching and count validation.
///
/// `request_video_frames` and `request_long_sides` hold sixteen bits each so the plan stays
/// small: a larger plan is moved by a block copy call on every request.
#[derive(Debug, Clone)]
pub(crate) struct MediaPlan {
    parts: Vec<MediaContentPart>,
    modalities: Vec<Modality>,
    counts: HashMap<Modality, usize>,
    /// Rate the request states for sampling its video clips: the default for this plan's clips
    /// in the gateway's own pipeline, ahead of the model's. No part's own, so it never decides
    /// placement.
    request_video_fps: Option<f64>,
    /// Frames the request states for sampling its video clips: in the gateway's own pipeline it
    /// lowers the frame budget in force under [`llm_multimodal::FrameSampling::UpTo`]; no effect
    /// at or above that budget. No part's own, so it never decides placement.
    request_video_frames: Option<NonZeroU16>,
    /// Long-side caps (image, then clip) the request states for parts that name none, for the
    /// gateway's own pipeline. No part's own, so they never decide placement.
    request_long_sides: (Option<NonZeroU16>, Option<NonZeroU16>),
    /// The spec's `language_model_reads_grids`, recorded when the plan is kept as media references
    /// for worker-side processing; `true` until the spec says otherwise.
    language_model_reads_grids: bool,
}

/// Every field empty except `language_model_reads_grids`, which is `true`: a
/// plan no spec answered for keeps the refusal of a language-model-only
/// decode worker.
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

    /// Carries what the request states for the gateway's own pipeline: `clips` (the video sampling
    /// rate, then frame count), called only for a plan with a video part, and `caps` (the long-side
    /// caps for image and video parts that name none: image cap, then clip cap), called only for a
    /// plan with an image or video part. A cap that sixteen bits do not hold is none.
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

    /// The rate the request states for sampling its video clips, if it
    /// states one in range and the plan holds a clip: the rate a clip can
    /// carry as its own.
    pub(crate) fn request_video_fps(&self) -> Option<f64> {
        self.request_video_fps
            .filter(|fps| llm_multimodal::sample_fps_in_range(*fps))
    }

    /// The rate the request states for its video clips whatever its size, if
    /// it is finite and above zero and the plan holds a clip: what the
    /// engine's default video loader reads, which holds a rate to no range
    /// ([`llm_multimodal::FrameSampling::UpTo`]).
    pub(crate) fn stated_video_fps(&self) -> Option<f64> {
        self.request_video_fps
    }

    /// The count of frames the request states for sampling its video clips,
    /// if it states one in range and the plan holds a clip.
    pub(crate) fn request_video_frames(&self) -> Option<usize> {
        self.request_video_frames
            .map(|count| usize::from(count.get()))
    }

    /// The plan's items of `modality` per source (`url`, `data_url`,
    /// `inline`): what the request carries, before any limit is applied.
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

    /// The source class of the plan's media across all modalities: `none` without media, `inline`
    /// when every item is a `data:` URL or carried bytes, `remote` when every item is a fetched
    /// URL, `hybrid` for a mix (inline images beside a fetched clip are `hybrid`).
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

    /// The plan's parts for the gateway's own pipeline. Where the model family sizes a part by a
    /// long-side cap (`sized_by_cap`), a part that names neither `max_long_side_pixel` nor a
    /// non-default `detail` (`low` / `high`) takes the request's cap for its modality: the image
    /// cap for an image given by URL or as base64 text, the clip cap for a video given by URL.
    /// Explicit `"auto"` / `"default"` counts as unset, so clients that always send
    /// `"detail": "auto"` still inherit request-level `mm_processor_kwargs`. Precedence:
    /// `part.max_long_side_pixel > part.detail (low/high) > request_long_sides > default`.
    /// Every other part (text, a byte-given image or video, image embeddings, audio) passes as is.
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

    /// Clear per-item `detail` overrides on every image and video part, when forwarding to a model
    /// whose spec ignores `detail` or to a worker-only / audio-carrying model whose fleet cannot
    /// apply `MediaRef.detail` and the router cannot preprocess the request either: the wire omits
    /// `detail` instead of triggering a worker refusal.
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

    /// Record the spec's answer (see [`PlaceholderTokens::language_model_reads_grids`]).
    pub(crate) fn set_language_model_reads_grids(&mut self, reads: bool) {
        self.language_model_reads_grids = reads;
    }

    /// Whether the model's language model computes token positions from the
    /// grid tensors. When it does not, a disaggregated decode side that
    /// pulls the prefill's KV derives its positions without them and can be
    /// served the prefill's media identity stripped to text and hashes.
    pub(crate) fn language_model_reads_grids(&self) -> bool {
        self.language_model_reads_grids
    }

    /// Whether every part is a plain image/audio/video URL without per-item
    /// processing hints, i.e. something a worker can fetch and process itself.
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

/// Model-specific structural anchor strings keyed by modality. String-format templates need the
/// actual anchor string, while OpenAI-format templates receive canonical `image` / `audio` /
/// `video` parts; the typed mapping keeps one image placeholder from being reused for every
/// modality.
#[derive(Debug, Clone)]
pub(crate) struct PlaceholderTokens {
    tokens: HashMap<Modality, String>,
    /// Modalities whose anchor a vLLM worker can expand itself.
    worker_expandable: HashMap<Modality, bool>,
    /// Multi-token text the template writes in place of an anchor, with that anchor.
    rendered_markers: Vec<(String, String)>,
    /// No registry spec matched: the router writes and checks no anchors or limits, so the media
    /// goes only to a worker that processes media itself, whose engine owns the placeholders,
    /// their expansion and the per-prompt limits.
    worker_only: bool,
    /// The spec's `language_model_reads_grids`; `true` for a model without a spec.
    language_model_reads_grids: bool,
    /// Whether the spec's pipeline resizes source media and applies per-item `detail` tiers
    /// (`ModelProcessorSpec::resizes_source_images`); `false` without a spec or if it ignores
    /// `detail`.
    resizes_source_images: bool,
}

/// Every field empty except `language_model_reads_grids`, which is `true`
/// until a spec answers.
impl Default for PlaceholderTokens {
    fn default() -> Self {
        Self {
            tokens: HashMap::new(),
            worker_expandable: HashMap::new(),
            rendered_markers: Vec::new(),
            worker_only: false,
            language_model_reads_grids: true,
            resizes_source_images: false,
        }
    }
}

impl PlaceholderTokens {
    /// For a model without a registry spec (see `worker_only`).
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

    /// Whether the model's language model computes token positions from the
    /// grid tensors: an M-RoPE model (the Qwen-VL family) does, and a
    /// disaggregated decode side stripped of them would mis-rotate every
    /// generated token. `true` when no spec answered.
    pub(crate) fn language_model_reads_grids(&self) -> bool {
        self.language_model_reads_grids
    }

    /// Record the spec's answer (see [`Self::resizes_source_images`]).
    pub(crate) fn set_resizes_source_images(&mut self, resizes: bool) {
        self.resizes_source_images = resizes;
    }

    /// Whether the model's spec resizes source media and applies per-item
    /// `detail` tiers (`false` when no spec answered or the family ignores
    /// `detail`).
    pub(crate) fn resizes_source_images(&self) -> bool {
        self.resizes_source_images
    }

    /// Whether a vLLM worker can expand the rendered anchor for `modality`
    /// itself: the spec's opt-in, or every modality of a model without a
    /// spec, whose template renders the engine's own placeholders.
    pub(crate) fn worker_expandable(&self, modality: Modality) -> bool {
        self.worker_only
            || self
                .worker_expandable
                .get(&modality)
                .copied()
                .unwrap_or(false)
    }
}

/// Validate a multimodal request against the model spec and resolve the structural anchors for
/// its active modalities in one config/spec lookup.
///
/// `engine_limits` are the per-request media limits the model's workers advertise for their
/// engine ([`super::engine_item_limits`]); the request is held to them here, before any fetch,
/// as the engine's own front end would (it never sees the precomputed inputs the router sends).
///
/// A model without a spec is refused only where the router would process the media itself
/// (`--mm-processing router`); otherwise it is marked worker-only (see
/// [`PlaceholderTokens::worker_only`]) and goes on to a worker that processes media itself. A
/// spec whose encoder input format the receiving engines do not read (`reads_format` false)
/// counts as no spec.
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
) -> Result<PlaceholderTokens> {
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

/// A failure of the placeholder preparation that the request itself causes and its client can
/// fix: more items than a limit takes, a modality or image override the spec does not take,
/// media for a model with no media spec on the router. The stage that finds it in a failure's
/// chain writes one WARN and marks its answer; every other preparation failure keeps the stage's
/// ERROR line, including those a site marks as [`DeploymentFault`].
#[derive(Debug)]
pub(crate) struct RequestRefusal(String);

impl RequestRefusal {
    /// Whether `error` is this refusal, at any depth of its chain.
    pub(crate) fn is(error: &anyhow::Error) -> bool {
        error.chain().any(|cause| cause.is::<Self>())
    }

    /// `message` as the failure for a registry `error`: this refusal for a
    /// variant the request brings (a modality the spec does not take, more
    /// items than its limit), a deployment fault for every other variant: one
    /// about the model's files, or one no request can bring (a modality
    /// counted twice, when the plan counts each modality once).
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

/// A failure of the placeholder preparation that its site knows as the deployment's own,
/// whatever the request holds: a `config.json` this gateway holds and cannot read or parse, a
/// spec's media limits or placeholder token that the model's files do not resolve, a vocabulary
/// without the token. The stage that finds it answers in the server's class
/// ([`super::preparation_fault_response`]). A failure with neither this mark nor
/// [`RequestRefusal`] keeps its 400, including unclassified failures resolving the model's
/// configuration directory (an absent or inaccessible configuration, local client or cache setup).
#[derive(Debug)]
pub(crate) struct DeploymentFault(pub(crate) String);

impl DeploymentFault {
    /// Whether `error` carries this mark: as its root, or as the context a
    /// site put on a cause it keeps.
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
) -> Result<PlaceholderTokens> {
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
        return Ok(PlaceholderTokens::worker_only());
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
    // The router's own limits, capped by the engine's where its workers
    // advertise one; the refusal names the limit and what set it.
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
    // The same numbers for the spec's own validation, so nothing downstream
    // loosens what the engine takes.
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

    Ok(placeholders)
}

/// Resolve the media-part ordering for a model from the same registry that owns
/// its placeholder/prompt logic: where media goes relative to text when the
/// template takes one string per message (a template that takes parts places
/// them itself, in the request's order). Falls back to the engine's media-first
/// placement when the model matches no spec.
pub(crate) async fn resolve_media_part_order(
    model_id: &str,
    tokenizer: &dyn TokenizerTrait,
    components: &MultimodalComponents,
    tokenizer_id: &str,
    tokenizer_source: &str,
) -> MediaPartOrder {
    let model_config = match components
        .config_registry
        .get_or_load(tokenizer_id, tokenizer_source)
        .await
    {
        Ok(config) => config,
        Err(_) => return MediaPartOrder::MediaFirst,
    };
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

/// The prompt text to tokenize: a text-rendered prompt gets each template
/// marker replaced by its anchor token (see
/// `ModelProcessorSpec::rendered_marker_for`); other prompts pass through.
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

/// Verify a rendered/tokenized multimodal prompt contains exactly one structural anchor for
/// every planned media item, before any media is fetched or preprocessed. Catches stale/custom
/// templates, adapter omissions, and literal internal anchors in user text.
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

/// The source index of a URL part in [`MediaPlan::source_counts`], as the tracker reads the URL
/// at the fetch: 1 for a `data:` URL, 0 for any other.
fn url_source(url: &str) -> usize {
    usize::from(FetchSourceKind::of_url(url) == FetchSourceKind::DataUrl)
}

/// The source index of a base64 part: the data URL it stands for.
const BASE64_SOURCE: usize = 1;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/plan/tests.rs"]
pub(crate) mod tests;
