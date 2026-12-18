use std::{
    collections::HashMap,
    fmt,
    future::Future,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

use anyhow::{Context, Result};
use dashmap::{mapref::entry::Entry as MapEntry, DashMap};
use llm_multimodal::{
    registry::{ModelRegistryError, RegistryResult},
    vision::processors::step3_vl::INCLUSIVE_WINDOW_KEY,
    AudioPreProcessor, EncoderDtype, MediaConnector, MediaConnectorConfig, Modality,
    ModelProcessorSpec, ModelRegistry, PreProcessorConfig, TransparencyPolicy, VisionPreProcessor,
};
use llm_tokenizer::registry::TokenizerRegistry;
use openai_protocol::worker::MmProcessingMode;
use parking_lot::RwLock;
use smg_worker::{
    connection::http_client::build_with,
    identity::basic::{RuntimeType, WorkerType},
    pd::pairing::PdPairingMode,
};
use tracing::{debug, warn};

use super::{
    inflight::MultimodalInflight,
    pixel_cache::{pixel_cache_with_budget, PixelCache},
    plan::DeploymentFault,
    process::preprocessor_config_for,
    settings::MultimodalSettings,
};
use crate::{observability::metrics::Metrics, policies::PolicyRegistry};

#[derive(Debug)]
pub(crate) struct MultimodalModelConfig {
    pub config: serde_json::Value,
    pub preprocessor_config: PreProcessorConfig,
    pub video_preprocessor_config: Option<PreProcessorConfig>,
    vision_processors: DashMap<&'static str, Arc<VisionProcessors>>,
    audio_processors: DashMap<&'static str, AudioProcessor>,
    image_fingerprints: RwLock<Vec<ImageFingerprint>>,
    runtime_overlays: RwLock<Vec<(RuntimeType, Option<Arc<MultimodalModelConfig>>)>>,
}

#[derive(Debug)]
struct ImageFingerprint {
    tokenizer_id: Box<str>,
    model_id: Box<str>,
    image_wire_dtype: Option<EncoderDtype>,
    transparency: TransparencyPolicy,
    value: u64,
}

impl ImageFingerprint {
    fn is_for(
        &self,
        tokenizer_id: &str,
        model_id: &str,
        image_wire_dtype: Option<EncoderDtype>,
        transparency: TransparencyPolicy,
    ) -> bool {
        self.image_wire_dtype == image_wire_dtype
            && self.transparency == transparency
            && &*self.tokenizer_id == tokenizer_id
            && &*self.model_id == model_id
    }
}

impl MultimodalModelConfig {
    pub(crate) fn new(
        config: serde_json::Value,
        preprocessor_config: PreProcessorConfig,
        video_preprocessor_config: Option<PreProcessorConfig>,
    ) -> Self {
        Self {
            config,
            preprocessor_config,
            video_preprocessor_config,
            vision_processors: DashMap::new(),
            audio_processors: DashMap::new(),
            image_fingerprints: RwLock::new(Vec::new()),
            runtime_overlays: RwLock::new(Vec::new()),
        }
    }

    /// `loader` is `Some` (whether the operator's kwargs set `do_resize`) only where the engine's
    /// loader laid the images out before this pipeline; the router's pipeline passes `None`.
    pub(crate) fn runtime_overlay(
        &self,
        spec: &dyn ModelProcessorSpec,
        runtime: RuntimeType,
        loader: Option<bool>,
    ) -> Option<Self> {
        if !has_runtime_overlay(runtime) {
            return None;
        }
        let window = spec.reads_inclusive_window_selector(&self.config);
        let resize = loader.filter(|_| spec.resizes_source_images());
        if !window && resize.is_none() {
            return None;
        }
        let mut image = self.preprocessor_config.clone();
        if window {
            // A 728 px long side keeps the rule of the smaller images.
            image
                .extra
                .insert(INCLUSIVE_WINDOW_KEY.into(), serde_json::json!(true));
        }
        let mut video = self.video_preprocessor_config.clone();
        if let Some(do_resize_stated) = resize {
            image.extra.insert(
                llm_multimodal::minimax_resize::SGLANG_RESIZE_KEY.into(),
                serde_json::json!(true),
            );
            image.extra.insert(
                llm_multimodal::minimax_resize::RESIZED_KEY.into(),
                serde_json::json!(true),
            );
            let mut frames = video
                .take()
                .unwrap_or_else(|| self.preprocessor_config.clone());
            // The day-0 builtin processor reads its frame cap from checkpoint size.
            let size = self.preprocessor_config.size.as_ref();
            let side = size
                .and_then(|size| size.get("height").zip(size.get("width")))
                .map_or(672, |(height, width)| (*height).max(*width));
            frames.max_pixels = Some((side as usize).saturating_mul(side as usize));
            // MiniMaxVLProcessor defaults videos_kwargs.do_resize to false: the
            // SGLang loader already aligned the byte frames before this stage.
            if !do_resize_stated {
                frames.do_resize = Some(false);
            }
            frames.extra.insert(
                llm_multimodal::minimax_resize::SGLANG_RESIZE_KEY.into(),
                serde_json::json!(true),
            );
            video = Some(frames);
        }
        Some(Self::new(self.config.clone(), image, video))
    }

    pub(crate) fn for_runtime(
        &self,
        spec: &dyn ModelProcessorSpec,
        runtime: RuntimeType,
    ) -> Option<Arc<Self>> {
        if !has_runtime_overlay(runtime) || !spec.reads_inclusive_window_selector(&self.config) {
            return None;
        }
        if let Some((_, built)) = self
            .runtime_overlays
            .read()
            .iter()
            .find(|(built_for, _)| *built_for == runtime)
        {
            return built.clone();
        }
        let built = self.runtime_overlay(spec, runtime, None).map(Arc::new);
        let mut overlays = self.runtime_overlays.write();
        match overlays.iter().find(|(built_for, _)| *built_for == runtime) {
            Some((_, first)) => first.clone(),
            None => {
                overlays.push((runtime, built.clone()));
                built
            }
        }
    }

    pub(crate) fn image_fingerprint(
        &self,
        tokenizer_id: &str,
        model_id: &str,
        image_wire_dtype: Option<EncoderDtype>,
        transparency: TransparencyPolicy,
        hash: impl FnOnce() -> Result<u64>,
    ) -> Result<u64> {
        if let Some(entry) = self
            .image_fingerprints
            .read()
            .iter()
            .find(|entry| entry.is_for(tokenizer_id, model_id, image_wire_dtype, transparency))
        {
            return Ok(entry.value);
        }
        let value = hash()?;
        let mut entries = self.image_fingerprints.write();
        if !entries
            .iter()
            .any(|entry| entry.is_for(tokenizer_id, model_id, image_wire_dtype, transparency))
        {
            entries.push(ImageFingerprint {
                tokenizer_id: tokenizer_id.into(),
                model_id: model_id.into(),
                image_wire_dtype,
                transparency,
                value,
            });
        }
        Ok(value)
    }

    pub(crate) fn vision_processors(&self, spec: &dyn ModelProcessorSpec) -> Arc<VisionProcessors> {
        // `DashMap::entry` takes a shard write lock even on hits.
        if let Some(built) = self.vision_processors.get(spec.name()) {
            return Arc::clone(&built);
        }
        self.vision_processors
            .entry(spec.name())
            .or_insert_with(|| Arc::new(VisionProcessors::build(spec, self)))
            .clone()
    }

    pub(crate) fn audio_processor(
        &self,
        spec: &dyn ModelProcessorSpec,
    ) -> Result<Arc<dyn AudioPreProcessor>> {
        // `DashMap::entry` takes a shard write lock even on hits.
        if let Some(cached) = self.audio_processors.get(spec.name()) {
            return cached.processor();
        }
        self.audio_processors
            .entry(spec.name())
            .or_insert_with(|| AudioProcessor::build(spec, self))
            .processor()
    }

    #[cfg(test)]
    pub(crate) fn with_vision_processors(
        self,
        spec: &'static str,
        processors: VisionProcessors,
    ) -> Self {
        self.vision_processors.insert(spec, Arc::new(processors));
        self
    }
}

fn has_runtime_overlay(runtime: RuntimeType) -> bool {
    runtime == RuntimeType::Sglang
}

pub(crate) struct VisionProcessors {
    spec: &'static str,
    image: RegistryResult<Arc<dyn VisionPreProcessor>>,
    video: RegistryResult<Arc<dyn VisionPreProcessor>>,
}

impl VisionProcessors {
    fn build(spec: &dyn ModelProcessorSpec, model_config: &MultimodalModelConfig) -> Self {
        let build = |modality| {
            let mut config = preprocessor_config_for(model_config, modality).clone();
            if spec.resizes_source_images()
                && modality == Modality::Image
                && !config
                    .get_extra::<bool>(llm_multimodal::minimax_resize::SGLANG_RESIZE_KEY)
                    .unwrap_or(false)
            {
                if config.max_pixels.is_some_and(|pixels| {
                    pixels != llm_multimodal::minimax_resize::IMAGE_MAX_TOTAL_PIXELS as usize
                }) || config.min_pixels.is_some_and(|pixels| pixels != 28 * 28)
                {
                    warn!(max_pixels = ?config.max_pixels, min_pixels = ?config.min_pixels,
                        "MiniMax M3 source image sizing overrides legacy area limits: use max_long_side_pixel for image size and encoder_budget for an engine token limit");
                }
                config.extra.insert(
                    llm_multimodal::minimax_resize::RESIZED_KEY.into(),
                    serde_json::json!(true),
                );
            }
            spec.vision_processor(&model_config.config, &config, modality)
                .map(Arc::from)
        };
        Self {
            spec: spec.name(),
            image: build(Modality::Image),
            video: build(Modality::Video),
        }
    }

    #[cfg(test)]
    pub(crate) fn of(spec: &'static str, processor: Arc<dyn VisionPreProcessor>) -> Self {
        Self {
            spec,
            image: Ok(processor.clone()),
            video: Ok(processor),
        }
    }

    pub(crate) fn image(&self) -> Result<&Arc<dyn VisionPreProcessor>> {
        self.processor(&self.image, Modality::Image)
    }

    pub(crate) fn video(&self) -> Result<&Arc<dyn VisionPreProcessor>> {
        self.processor(&self.video, Modality::Video)
    }

    fn processor<'a>(
        &self,
        built: &'a RegistryResult<Arc<dyn VisionPreProcessor>>,
        modality: Modality,
    ) -> Result<&'a Arc<dyn VisionPreProcessor>> {
        built.as_ref().map_err(|error| {
            anyhow::anyhow!(
                "The {modality} processor of model spec {} cannot be built: {error}",
                self.spec
            )
        })
    }
}

impl fmt::Debug for VisionProcessors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn name(
            built: &RegistryResult<Arc<dyn VisionPreProcessor>>,
        ) -> Result<&'static str, &ModelRegistryError> {
            built.as_ref().map(|processor| processor.model_name())
        }
        f.debug_struct("VisionProcessors")
            .field("spec", &self.spec)
            .field("image", &name(&self.image))
            .field("video", &name(&self.video))
            .finish()
    }
}

struct AudioProcessor {
    spec: &'static str,
    built: RegistryResult<Option<Arc<dyn AudioPreProcessor>>>,
}

impl AudioProcessor {
    fn build(spec: &dyn ModelProcessorSpec, model_config: &MultimodalModelConfig) -> Self {
        let config = preprocessor_config_for(model_config, Modality::Audio);
        Self {
            spec: spec.name(),
            built: spec
                .audio_processor(&model_config.config, config)
                .map(|processor| processor.map(Arc::from)),
        }
    }

    fn processor(&self) -> Result<Arc<dyn AudioPreProcessor>> {
        match &self.built {
            Ok(Some(processor)) => Ok(Arc::clone(processor)),
            Ok(None) => Err(anyhow::anyhow!(
                "No audio processor registered for model spec: {}",
                self.spec
            )),
            Err(error) => Err(anyhow::anyhow!(
                "The audio processor of model spec {} cannot be built: {error}",
                self.spec
            )),
        }
    }
}

impl fmt::Debug for AudioProcessor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioProcessor")
            .field("spec", &self.spec)
            .field("built", &self.built.as_ref().map(Option::is_some))
            .finish()
    }
}

enum ConfigEntry {
    Cached {
        config: Arc<MultimodalModelConfig>,
        load_epoch: Option<u64>,
    },
    Loading {
        epoch: u64,
        active: usize,
    },
}

enum LoadSlot<'a> {
    Hit(Arc<MultimodalModelConfig>),
    InFlight(InFlightLoad<'a>),
}

enum CommitOutcome {
    Cached,
    Reused,
    SkippedEvicted,
}

struct InFlightLoad<'a> {
    registry: &'a MultimodalConfigRegistry,
    tokenizer_id: &'a str,
    epoch: u64,
    armed: bool,
}

impl InFlightLoad<'_> {
    fn commit(
        mut self,
        model_config: Arc<MultimodalModelConfig>,
    ) -> (Arc<MultimodalModelConfig>, CommitOutcome) {
        // Check tokenizer liveness outside `entries`'s shard lock so no lock nesting exists.
        if !self.registry.is_tokenizer_registered(self.tokenizer_id) {
            return (model_config, CommitOutcome::SkippedEvicted);
        }
        self.armed = false;
        let Some(mut entry) = self.registry.entries.get_mut(self.tokenizer_id) else {
            return (model_config, CommitOutcome::SkippedEvicted);
        };
        match &mut *entry {
            ConfigEntry::Loading { epoch, .. } if *epoch == self.epoch => {
                *entry = ConfigEntry::Cached {
                    config: Arc::clone(&model_config),
                    load_epoch: Some(self.epoch),
                };
                (model_config, CommitOutcome::Cached)
            }
            ConfigEntry::Cached { config, load_epoch } if *load_epoch == Some(self.epoch) => {
                (Arc::clone(config), CommitOutcome::Reused)
            }
            _ => (model_config, CommitOutcome::SkippedEvicted),
        }
    }
}

impl Drop for InFlightLoad<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.registry
            .entries
            .remove_if_mut(self.tokenizer_id, |_, entry| match entry {
                ConfigEntry::Loading { epoch, active } if *epoch == self.epoch => {
                    *active -= 1;
                    *active == 0
                }
                _ => false,
            });
    }
}

/// Config-resolution policy recorded during tokenizer registration for a tokenizer UUID,
/// distinguishing an explicit factory decision from an unregistered entry.
#[derive(Debug, Clone)]
enum RegisteredConfigSource {
    /// Resolve `config.json` and optional processor configs from this pinned Hub commit and
    /// subdirectory (`""` for the repository root).
    PinnedHub { revision: String, subdir: String },
    /// Registration reported `ModelConfigSource::ConfigJson` (a local `config.json`, which wins
    /// over a `tekken.json` beside it), `ModelConfigSource::None`, or a worker bundle without a
    /// preloaded multimodal config: resolve `config.json` only and never derive from a
    /// `tekken.json`.
    ConfigJsonOnly,
}

/// Shared cache of multimodal model configuration files keyed by tokenizer UUID.
///
/// Sources of data:
/// 1. Preloaded from `GetTokenizer` bundles or tekken-only snapshots during tokenizer registration.
/// 2. Lazy-loaded from local disk / HF on first multimodal request.
pub struct MultimodalConfigRegistry {
    entries: DashMap<String, ConfigEntry>,
    next_epoch: AtomicU64,
    tokenizer_registry: Option<Arc<TokenizerRegistry>>,
    config_sources: DashMap<String, RegisteredConfigSource>,
}

impl MultimodalConfigRegistry {
    /// Build a registry without tokenizer liveness checks, for the worker path and tests.
    pub(crate) fn new() -> Self {
        Self {
            entries: DashMap::new(),
            next_epoch: AtomicU64::new(1),
            tokenizer_registry: None,
            config_sources: DashMap::new(),
        }
    }

    pub(crate) fn with_tokenizer_registry(tokenizer_registry: Arc<TokenizerRegistry>) -> Self {
        Self {
            entries: DashMap::new(),
            next_epoch: AtomicU64::new(1),
            tokenizer_registry: Some(tokenizer_registry),
            config_sources: DashMap::new(),
        }
    }

    fn is_tokenizer_registered(&self, tokenizer_id: &str) -> bool {
        self.tokenizer_registry
            .as_ref()
            .is_none_or(|registry| registry.contains_id(tokenizer_id))
    }

    pub(crate) fn get(&self, tokenizer_id: &str) -> Option<Arc<MultimodalModelConfig>> {
        match self.entries.get(tokenizer_id).as_deref() {
            Some(ConfigEntry::Cached { config, .. }) => Some(Arc::clone(config)),
            Some(ConfigEntry::Loading { .. }) | None => None,
        }
    }

    pub(crate) fn insert(&self, tokenizer_id: String, config: Arc<MultimodalModelConfig>) {
        self.entries.insert(
            tokenizer_id,
            ConfigEntry::Cached {
                config,
                load_epoch: None,
            },
        );
    }

    /// Record the pinned Hub commit and subdirectory (`""` for the repository root) where
    /// `config.json` and processor configs live for `tokenizer_id`, so lazy loading resolves that
    /// exact revision instead of `refs/main`.
    pub(crate) fn register_pinned_hub_config(
        &self,
        tokenizer_id: String,
        revision: String,
        subdir: String,
    ) {
        self.config_sources.insert(
            tokenizer_id,
            RegisteredConfigSource::PinnedHub { revision, subdir },
        );
    }

    /// Record that `tokenizer_id` must resolve `config.json` only during lazy loading and never
    /// derive multimodal settings from a `tekken.json` (used when registration resolved
    /// `config.json`, a non-Tekken tokenizer, or a worker bundle without a preloaded multimodal
    /// config).
    pub(crate) fn register_config_json_only(&self, tokenizer_id: String) {
        self.config_sources
            .insert(tokenizer_id, RegisteredConfigSource::ConfigJsonOnly);
    }

    /// Drop the cached config for a tokenizer. Called when a tokenizer is removed so stale
    /// entries do not accumulate: tokenizer IDs are regenerated on each registration.
    /// Callers take the tokenizer out of the attached `TokenizerRegistry` first: a load begun
    /// between the two removals would pass `commit`'s liveness check and cache an orphan.
    pub(crate) fn remove(&self, tokenizer_id: &str) -> Option<Arc<MultimodalModelConfig>> {
        self.config_sources.remove(tokenizer_id);
        match self.entries.remove(tokenizer_id) {
            Some((_, ConfigEntry::Cached { config, .. })) => Some(config),
            Some((_, ConfigEntry::Loading { .. })) | None => None,
        }
    }

    fn begin_load<'a>(&'a self, tokenizer_id: &'a str) -> LoadSlot<'a> {
        let epoch = match self.entries.entry(tokenizer_id.to_owned()) {
            MapEntry::Occupied(mut occupied) => match occupied.get_mut() {
                ConfigEntry::Cached { config, .. } => return LoadSlot::Hit(Arc::clone(config)),
                ConfigEntry::Loading { epoch, active } => {
                    *active += 1;
                    *epoch
                }
            },
            MapEntry::Vacant(vacant) => {
                let epoch = self.next_epoch.fetch_add(1, Ordering::Relaxed);
                vacant.insert(ConfigEntry::Loading { epoch, active: 1 });
                epoch
            }
        };
        LoadSlot::InFlight(InFlightLoad {
            registry: self,
            tokenizer_id,
            epoch,
            armed: true,
        })
    }

    pub(crate) async fn get_or_load(
        &self,
        tokenizer_id: &str,
        tokenizer_source: &str,
    ) -> Result<Arc<MultimodalModelConfig>> {
        if let Some(cached) = self.get(tokenizer_id) {
            debug!(%tokenizer_id, "multimodal config cache hit");
            return Ok(cached);
        }

        let registered_source = self
            .config_sources
            .get(tokenizer_id)
            .map(|entry| entry.clone());
        // Box the cold miss path off per-request futures so a growing loader
        // does not bump their jemalloc size class.
        Box::pin(
            self.get_or_load_with(tokenizer_id, tokenizer_source, || async {
                match registered_source {
                    Some(RegisteredConfigSource::PinnedHub { revision, subdir }) => {
                        llm_multimodal::hub::resolve_pinned_model_config_dir(
                            tokenizer_source,
                            &revision,
                            &subdir,
                        )
                        .await
                    }
                    Some(RegisteredConfigSource::ConfigJsonOnly) => {
                        llm_multimodal::hub::resolve_model_config_json_dir(tokenizer_source).await
                    }
                    None => llm_multimodal::hub::resolve_model_config_dir(tokenizer_source).await,
                }
            }),
        )
        .await
    }

    async fn get_or_load_with<F, Fut>(
        &self,
        tokenizer_id: &str,
        tokenizer_source: &str,
        resolve_dir: F,
    ) -> Result<Arc<MultimodalModelConfig>>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<std::path::PathBuf>>,
    {
        let load = match self.begin_load(tokenizer_id) {
            LoadSlot::Hit(cached) => {
                debug!(%tokenizer_id, "multimodal config cache hit");
                return Ok(cached);
            }
            LoadSlot::InFlight(load) => load,
        };

        debug!(
            %tokenizer_id,
            %tokenizer_source,
            "multimodal config cache miss, loading"
        );

        let base_dir = resolve_dir().await.map_err(|error| {
            // This sentence is the client's: the source's path stays in the cause under it, which
            // only the log writes.
            let sentence = if llm_multimodal::hub::LocalSourceWithoutConfig::is(&error) {
                "Failed to resolve model config directory: the model's local source has no config.json"
                    .to_string()
            } else {
                format!("Failed to resolve model config directory for '{tokenizer_source}'")
            };
            error.context(sentence)
        })?;

        // From here the configuration is one this gateway holds, in the model's directory or in
        // its hub cache: a failure to read or parse it is the deployment's own whatever the
        // request holds, and carries the mark the preparation's stage answers by. Failures to
        // resolve the directory, above, are unmarked.
        // Only a tokenizer registration recorded no decision for may derive from `tekken.json`.
        let allow_tekken_fallback = !self.config_sources.contains_key(tokenizer_id);
        let model_config = Arc::new(load_multimodal_config_from_dir(
            &base_dir,
            allow_tekken_fallback,
        )?);

        let (model_config, outcome) = load.commit(model_config);
        match outcome {
            CommitOutcome::Cached => debug!(%tokenizer_id, "multimodal config loaded and cached"),
            CommitOutcome::Reused => {
                debug!(%tokenizer_id, "multimodal config loaded; reusing cached entry");
            }
            CommitOutcome::SkippedEvicted => {
                debug!(
                    %tokenizer_id,
                    "multimodal config loaded after eviction; skipping cache"
                );
            }
        }
        Ok(model_config)
    }
}

/// Build a Mistral3/Pixtral config from `tekken.json`'s `image` (or legacy `multimodal`) block,
/// else a config no media spec matches (a text-only checkpoint, refused like a text-only
/// `config.json` and cached so subsequent image requests do not re-resolve or re-parse
/// `tekken.json`).
pub(crate) fn multimodal_config_from_tekken(path: &Path) -> Result<MultimodalModelConfig> {
    Ok(
        match llm_multimodal::mistral3_config_from_tekken_file(path)? {
            Some((config, preprocessor_config)) => {
                MultimodalModelConfig::new(config, preprocessor_config, None)
            }
            None => MultimodalModelConfig::new(
                serde_json::json!({}),
                PreProcessorConfig::default(),
                None,
            ),
        },
    )
}

/// Load multimodal model configuration from `base_dir`: `config.json` with optional preprocessor
/// configs, or — when `allow_tekken_fallback` is true, `config.json` is absent, and `tekken.json`
/// is present — a Mistral3/Pixtral configuration derived from `tekken.json`. The derived
/// configuration takes its image processing from `tekken.json`, as `mistral_common` does: a
/// processor config without a `config.json` beside it is not a Hugging Face checkpoint and is not
/// read.
fn load_multimodal_config_from_dir(
    base_dir: &Path,
    allow_tekken_fallback: bool,
) -> Result<MultimodalModelConfig> {
    let config_path = base_dir.join("config.json");
    let tekken_path = base_dir.join("tekken.json");
    if allow_tekken_fallback && !config_path.exists() && tekken_path.exists() {
        return multimodal_config_from_tekken(&tekken_path).with_context(|| {
            DeploymentFault(format!(
                "Failed to parse tekken.json at {}",
                tekken_path.display()
            ))
        });
    }

    let config: serde_json::Value = std::fs::read_to_string(&config_path)
        .with_context(|| {
            DeploymentFault(format!(
                "Failed to read config.json at {}",
                config_path.display()
            ))
        })
        .and_then(|s| {
            serde_json::from_str(&s).with_context(|| {
                DeploymentFault(format!(
                    "Failed to parse config.json at {}",
                    config_path.display()
                ))
            })
        })?;

    // preprocessor_config.json is optional: each vision processor supplies its own
    // model-specific defaults, so a missing or unparsable file falls back to
    // `PreProcessorConfig::default()`, as the bundle preload path in
    // `try_load_multimodal_config` does.
    let preprocessor_config = load_image_preprocessor_config(base_dir).unwrap_or_else(|| {
        debug!(
            path = %base_dir.display(),
            "No image preprocessor config found; using PreProcessorConfig defaults"
        );
        PreProcessorConfig::default()
    });
    let video_preprocessor_config = load_video_preprocessor_config(base_dir);

    Ok(MultimodalModelConfig::new(
        config,
        preprocessor_config,
        video_preprocessor_config,
    ))
}

impl Default for MultimodalConfigRegistry {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn load_preprocessor_config_file(
    path: &Path,
    label: &str,
) -> Option<PreProcessorConfig> {
    if !path.exists() {
        return None;
    }

    match std::fs::read_to_string(path) {
        Ok(config_str) => match PreProcessorConfig::from_json(&config_str) {
            Ok(config) => Some(config),
            Err(e) => {
                warn!(
                    path = %path.display(),
                    error = %e,
                    "Failed to parse {label}"
                );
                None
            }
        },
        Err(e) => {
            warn!(
                path = %path.display(),
                error = %e,
                "Failed to read {label}"
            );
            None
        }
    }
}

pub(crate) fn load_video_preprocessor_config(base_dir: &Path) -> Option<PreProcessorConfig> {
    let video_path = base_dir.join("video_preprocessor_config.json");
    if let Some(config) =
        load_preprocessor_config_file(&video_path, "video_preprocessor_config.json")
    {
        return Some(config);
    }

    let processor_path = base_dir.join("processor_config.json");
    if !processor_path.exists() {
        return None;
    }

    let processor_config = match std::fs::read_to_string(&processor_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
    {
        Some(config) => config,
        None => {
            warn!(
                path = %processor_path.display(),
                "Failed to load processor_config.json for video_processor"
            );
            return None;
        }
    };

    let video_processor = processor_config.get("video_processor")?;
    match PreProcessorConfig::from_value(video_processor.clone()) {
        Ok(config) => Some(config),
        Err(error) => {
            warn!(
                path = %processor_path.display(),
                error = %error,
                "Failed to parse video_processor from processor_config.json"
            );
            None
        }
    }
}

pub(crate) fn load_image_preprocessor_config(base_dir: &Path) -> Option<PreProcessorConfig> {
    // Native policy files are authoritative. A malformed file must not select an unrelated
    // generic policy. The native processor rejects empty defaults.
    let native_path = base_dir.join("image_preprocessing.json");
    if native_path.exists() {
        return load_preprocessor_config_file(&native_path, "image_preprocessing.json");
    }
    with_feature_extractor_section(load_image_processor_section(base_dir), base_dir)
}

fn load_image_processor_section(base_dir: &Path) -> Option<PreProcessorConfig> {
    let image_path = base_dir.join("preprocessor_config.json");
    if let Some(config) = load_preprocessor_config_file(&image_path, "preprocessor_config.json") {
        return Some(config);
    }

    let processor_path = base_dir.join("processor_config.json");
    if !processor_path.exists() {
        return None;
    }
    let processor_config = match std::fs::read_to_string(&processor_path)
        .ok()
        .and_then(|config| serde_json::from_str::<serde_json::Value>(&config).ok())
    {
        Some(config) => config,
        None => {
            warn!(
                path = %processor_path.display(),
                "Failed to read or parse processor_config.json for the image fallback"
            );
            return None;
        }
    };
    let image_processor = processor_config.get("image_processor")?;
    PreProcessorConfig::from_value(image_processor.clone())
        .inspect_err(|error| {
            warn!(
                path = %processor_path.display(),
                error = %error,
                "Failed to parse image_processor from processor_config.json"
            );
        })
        .ok()
}

fn with_feature_extractor_section(
    config: Option<PreProcessorConfig>,
    base_dir: &Path,
) -> Option<PreProcessorConfig> {
    let processor_path = base_dir.join("processor_config.json");
    let section = std::fs::read_to_string(&processor_path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(
            |processor_config| match processor_config.get("feature_extractor") {
                Some(serde_json::Value::Object(section)) => Some(section.clone()),
                _ => None,
            },
        );
    let Some(section) = section else {
        return config;
    };
    let mut config = config.unwrap_or_default();
    for (key, value) in section {
        config.extra.entry(key).or_insert(value);
    }
    Some(config)
}

pub(crate) struct MultimodalComponents {
    pub media_connector: Arc<MediaConnector>,
    pub model_registry: Arc<ModelRegistry>,
    pub config_registry: Arc<MultimodalConfigRegistry>,
    pub pixel_cache: Option<Arc<PixelCache>>,
    pub modality_limit_overrides: HashMap<Modality, usize>,
    pub processing: MmProcessingMode,
    pub drain_fetches_on_error: bool,
    pub inflight: Option<Arc<MultimodalInflight>>,
    pub video_frame_budget: Option<usize>,
    pub video_start_fps: Option<f64>,
    pub pixels_go_to: WorkerType,
    pub policy_registry: Option<Arc<PolicyRegistry>>,
}

impl MultimodalComponents {
    #[cfg(test)]
    pub fn new(
        config_registry: Arc<MultimodalConfigRegistry>,
        image_limit_override: Option<usize>,
        max_inflight_bytes: Option<usize>,
        settings: &MultimodalSettings,
    ) -> Result<Self> {
        Self::with_shared_connector(
            config_registry,
            image_limit_override,
            max_inflight_bytes,
            settings,
            &OnceLock::new(),
        )
    }

    /// Every call that shares one `shared_connector` must pass the same `settings`: a connector
    /// taken from it enforces the settings it was built from.
    pub fn with_shared_connector(
        config_registry: Arc<MultimodalConfigRegistry>,
        image_limit_override: Option<usize>,
        max_inflight_bytes: Option<usize>,
        settings: &MultimodalSettings,
        shared_connector: &OnceLock<Arc<MediaConnector>>,
    ) -> Result<Self> {
        let connector_config = MediaConnectorConfig {
            allowed_domains: settings.allowed_media_domains.value.clone(),
            allow_private_hosts: settings.allow_private_media_hosts.value,
            fetch_timeout: std::time::Duration::from_millis(settings.fetch_timeout_ms.value),
            video_fetch_timeout: std::time::Duration::from_millis(
                settings.video_fetch_timeout_ms.value,
            ),
            fetch_retry: settings.media_fetch_retry_config(),
            ..MediaConnectorConfig::default()
        };
        tracing::info!(
            allowed_media_domains =
                ?llm_multimodal::effective_allowed_domains(connector_config.allowed_domains.as_deref()),
            allow_private_media_hosts = connector_config.allow_private_hosts,
            allow_private_media_hosts_source = settings.allow_private_media_hosts.source.as_str(),
            fetch_max_retries = connector_config.fetch_retry.max_retries,
            "media fetch policy for router-side processing"
        );
        let media_connector = match shared_connector.get() {
            Some(connector) => Arc::clone(connector),
            None => Arc::new(
                build_with(
                    || {
                        crate::server::http_client_builder()
                            .timeout(std::time::Duration::from_secs(30))
                    },
                    false,
                    "media HTTP client",
                    |client| MediaConnector::new(client, connector_config.clone()),
                )
                .map_err(anyhow::Error::msg)?,
            ),
        };

        super::report_jpeg_decoder();
        super::enforce_jpeg_decoder_policy(settings.turbojpeg.value)?;
        tracing::info!(
            policy = %settings.turbojpeg.value,
            source = settings.turbojpeg.source.as_str(),
            "TurboJPEG policy"
        );
        let processing = settings.processing.value;
        tracing::info!(
            mode = %processing,
            source = settings.processing.source.as_str(),
            "multimodal processing mode"
        );
        tracing::info!(
            on = settings.one_pass_wire.value,
            source = settings.one_pass_wire.source.as_str(),
            "multimodal one-pass wire write"
        );

        Metrics::init_mm_inflight_series();
        let inflight = max_inflight_bytes
            .map(|bytes| {
                let inflight = MultimodalInflight::new(bytes);
                anyhow::ensure!(
                    inflight.budget_bytes() > 0,
                    "multimodal_max_inflight_bytes is {bytes}, too little to admit any request \
                     carrying media; leave it unset to hold an unbounded amount"
                );
                Ok(Arc::new(inflight))
            })
            .transpose()?;

        // Set only here, after the fallible steps, so a failed build leaves no connector behind.
        let media_connector = Arc::clone(shared_connector.get_or_init(|| media_connector));
        Ok(Self {
            media_connector,
            model_registry: Arc::new(ModelRegistry::default()),
            config_registry,
            pixel_cache: pixel_cache_with_budget(settings.pixel_cache_mb.value),
            modality_limit_overrides: image_limit_override
                .map(|limit| HashMap::from([(Modality::Image, limit)]))
                .unwrap_or_default(),
            processing,
            drain_fetches_on_error: false,
            inflight,
            video_frame_budget: None,
            video_start_fps: None,
            pixels_go_to: WorkerType::Regular,
            policy_registry: None,
        })
    }

    pub(crate) fn pd_pairing_mode(&self) -> PdPairingMode {
        self.policy_registry
            .as_ref()
            .map_or_else(PdPairingMode::default, |policies| {
                policies.pd_pairing_mode()
            })
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/config/tests.rs"]
pub(crate) mod tests;
