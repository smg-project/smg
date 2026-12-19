//! Startup, worker registration and API requests should use this workflow so validation,
//! deduplication and caching agree.

use std::{collections::HashSet, sync::Arc, time::Duration};

use async_trait::async_trait;
use dashmap::DashMap;
use llm_tokenizer::{
    cache::{CacheConfig, CachedTokenizer},
    chat_template::ChatTemplateLoadError,
    factory,
    registry::{LoadOutcome, TokenizerRegistry},
    traits::Tokenizer,
};
use serde::{Deserialize, Serialize};
use smg_grpc_client::{tokenizer_bundle, tokenizer_bundle::StreamBundle};
use smg_worker::{
    identity::basic::{is_tls_policy_current, ConnectionMode, RuntimeType, Worker},
    worker::{EngineDial, WorkerStatus},
};
use tracing::{debug, error, info, warn};
use wfaas::{
    BackoffStrategy, FailureAction, RetryPolicy, StepDefinition, StepExecutor, StepId, StepResult,
    WorkflowContext, WorkflowDefinition, WorkflowError, WorkflowResult,
};

use super::{
    data::{require_app_context, TokenizerWorkflowData},
    tokenizer_shares::{self, FilesRead},
};
use crate::{
    app_context::AppContext,
    config::{TokenizerCacheConfig, TEMPLATE_PARSER},
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            backend_client::get_backend_client,
            multimodal::{
                load_image_preprocessor_config, load_video_preprocessor_config,
                multimodal_config_from_tekken, MultimodalModelConfig,
            },
        },
    },
    workflow::steps::local::ReleaseTokenizerStep,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerConfigRequest {
    /// Pre-generated UUID for this tokenizer
    pub id: String,
    /// Nonempty, user-provided registry name.
    pub name: String,
    /// Nonempty local path or Hugging Face model ID.
    pub source: String,
    pub chat_template_path: Option<String>,
    /// Enabling L0 or L1 wraps the tokenizer in `CachedTokenizer`.
    #[serde(default)]
    pub cache_config: Option<TokenizerCacheConfig>,
    /// API callers should set this to `true` to fail on duplicate names. By default (`false`),
    /// the step succeeds on a duplicate and uses the existing ID.
    #[serde(default)]
    pub fail_on_duplicate: bool,
    /// Worker registration sets this so a new entry is released with the model's last worker.
    /// Startup and operator requests leave it false.
    #[serde(skip)]
    pub for_worker: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerRemovalRequest {
    /// UUID of the tokenizer to remove
    pub id: String,
}

/// For a served model missing its tokenizer, a recorded failure yields HTTP 503
/// `tokenizer_load_failed` without `Retry-After`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerLoadFailure {
    /// Neither the worker labels (`tokenizer_path`, `model_path`, `model_id`) nor the router
    /// flags (`--tokenizer-path`, `--model-path`) supply a nonempty source.
    NoSource,
    /// The registration workflow failed; its error, for the log.
    Failed(String),
    /// The model's tokenizer was removed (`DELETE /v1/tokenizers/{id}`)
    /// while the model is still served; nothing reloads it on its own.
    Removed,
}

impl TokenizerLoadFailure {
    /// Expose only the failure class in responses. Paths and error text belong in the gateway log.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::NoSource => {
                "no tokenizer source in the worker's labels (tokenizer_path, model_path, model_id) or the router configuration"
            }
            Self::Failed(_) => "the load failed; see the gateway log",
            Self::Removed => "the tokenizer was removed; register one again",
        }
    }
}

#[derive(Debug, Default)]
struct ModelLoadState {
    in_flight: u32,
    failure: Option<TokenizerLoadFailure>,
}

/// A model is pending while any accepted load is in flight, regardless of earlier failures.
/// With autoload enabled, requests for a served model missing its tokenizer get a retry hint
/// unless a [`TokenizerLoadFailure`] is recorded.
#[derive(Debug, Default)]
pub struct TokenizerLoadFailures {
    by_model: DashMap<String, ModelLoadState>,
}

impl TokenizerLoadFailures {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count the load and clear any failure while holding the queue slot, just before handoff.
    /// Even a job that finishes immediately must find its count.
    pub fn load_started(&self, model: &str) {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        state.in_flight += 1;
        state.failure = None;
    }

    /// Returns `true` when no loads remain for this model, including when [`Self::load_started`]
    /// was never called. In that case this creates no state.
    pub fn load_ended(&self, model: &str) -> bool {
        let Some(mut state) = self.by_model.get_mut(model) else {
            return true;
        };
        state.in_flight = state.in_flight.saturating_sub(1);
        let last = state.in_flight == 0;
        drop(state);
        self.forget_if_blank(model);
        last
    }

    /// Ignore failures while a load is in flight. Otherwise return `true` only when the failure
    /// changes or first appears, so callers can log it once per model and entry.
    pub fn record(&self, model: &str, failure: TokenizerLoadFailure) -> bool {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        if state.in_flight > 0 {
            return false;
        }
        let newly = state.failure.as_ref() != Some(&failure);
        state.failure = Some(failure);
        newly
    }

    /// Clear the failure after success. Returns whether there was one.
    pub fn clear(&self, model: &str) -> bool {
        let Some(mut state) = self.by_model.get_mut(model) else {
            return false;
        };
        let had = state.failure.take().is_some();
        drop(state);
        self.forget_if_blank(model);
        had
    }

    /// The model's recorded failure, unless a load is in flight.
    pub fn get(&self, model: &str) -> Option<TokenizerLoadFailure> {
        self.by_model
            .get(model)
            .filter(|state| state.in_flight == 0)
            .and_then(|state| state.failure.clone())
    }

    fn forget_if_blank(&self, model: &str) {
        self.by_model.remove_if(model, |_, state| {
            state.in_flight == 0 && state.failure.is_none()
        });
    }
}

/// Call when a worker, operator or startup registration job ends. Success clears the failure.
/// Record a failure only for the last load in flight of a served model without a tokenizer.
/// A failed duplicate leaves the existing registration intact.
pub fn note_tokenizer_load_outcome(
    failures: &TokenizerLoadFailures,
    registry: &TokenizerRegistry,
    workers: &WorkerRegistry,
    model: &str,
    result: &Result<String, String>,
) {
    let last = failures.load_ended(model);
    match result {
        Ok(_) => {
            failures.clear(model);
        }
        Err(_) if !last || registry.contains(model) => {}
        Err(error) if !workers.contains_model(model) => {
            debug!(
                name = %model,
                error = %error,
                "Tokenizer load failed for a name no served model carries; nothing to record"
            );
        }
        Err(error) => {
            if failures.record(model, TokenizerLoadFailure::Failed(error.clone())) {
                warn!(
                    model = %model,
                    error = %error,
                    "Tokenizer load failed for a served model; its requests answer 503 tokenizer_load_failed until a tokenizer is registered"
                );
            }
        }
    }
}

/// Record [`TokenizerLoadFailure::Removed`] for a still-served model unless a load is in flight.
pub fn note_tokenizer_removed(
    failures: &TokenizerLoadFailures,
    workers: &WorkerRegistry,
    name: &str,
) {
    if workers.contains_model(name) && failures.record(name, TokenizerLoadFailure::Removed) {
        warn!(
            model = %name,
            "Tokenizer removed for a served model; its requests answer 503 tokenizer_load_failed until a tokenizer is registered"
        );
    }
}

pub struct LoadTokenizerStep;

#[async_trait]
impl StepExecutor<TokenizerWorkflowData> for LoadTokenizerStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<TokenizerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let config = &context.data.config;
        let app_context = require_app_context(context.data.app_context.as_ref())?.clone();

        info!(
            "Loading tokenizer '{}' (id: {}) from source: {}{}",
            config.name,
            config.id,
            config.source,
            if config.cache_config.is_some() {
                " with caching"
            } else {
                ""
            }
        );

        let id = config.id.clone();
        let name = config.name.clone();
        let source = config.source.clone();
        let chat_template = config.chat_template_path.clone();
        let cache_config = config.cache_config.clone();
        let for_worker = config.for_worker;

        let result = app_context
            .tokenizer_registry
            .load(&id, &name, &source, || {
                let source = source.clone();
                let chat_template = chat_template.clone();
                let cache_cfg = cache_config.clone();
                let app_context = app_context.clone();
                let name = name.clone();
                let id = id.clone();
                async move {
                    let tokenizer = load_tokenizer(
                        &app_context,
                        &id,
                        &name,
                        &source,
                        chat_template.as_deref(),
                        cache_cfg,
                    )
                    .await?;
                    // Record ownership under the per-name lock before publication so readers
                    // can identify worker-loaded entries as soon as they appear.
                    if for_worker {
                        app_context.worker_loaded_tokenizers.insert(id);
                    }
                    Ok(tokenizer)
                }
            })
            .await;

        match result {
            Ok(outcome) => {
                let vocab_size = note_load_outcome(&app_context, config, &outcome)?;
                // Recheck after publication. If the last worker left mid-load, its removal
                // could not release the unpublished entry.
                if for_worker && matches!(outcome, LoadOutcome::Loaded { .. }) {
                    ReleaseTokenizerStep::release_if_unserved(&app_context, &name);
                }

                if let Some(size) = vocab_size {
                    context.data.vocab_size = Some(size);
                }

                Ok(StepResult::Success)
            }
            Err(e) => {
                error!("Failed to load tokenizer '{}': {}", name, e);
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("load_tokenizer"),
                    message: e.to_string(),
                })
            }
        }
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }
}

/// Try a local path or Hugging Face first, then a gRPC worker bundle on failure.
/// With remote code enabled, a `ChatTemplateLoadError` skips the fallback even for
/// an untrusted registration source.
async fn load_tokenizer(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    source: &str,
    chat_template: Option<&str>,
    cache_cfg: Option<TokenizerCacheConfig>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let config = &app_context.router_config;
    // Only the source selected at startup may execute checkpoint code.
    let trust_remote_code = config.trust_remote_code.then(|| {
        config
            .tokenizer_path
            .as_deref()
            .or(config.model_path.as_deref())
            == Some(source)
    });
    let base_tokenizer = match load_from_source_with_multimodal(
        source,
        chat_template,
        trust_remote_code,
    )
    .await
    {
        Ok((tokenizer, preloaded)) => {
            match preloaded {
                PreloadedMultimodal::Config(cfg) => {
                    app_context
                        .multimodal_config_registry
                        .insert(tokenizer_id.to_string(), cfg);
                    info!(
                        tokenizer_id = %tokenizer_id,
                        tokenizer_name = %model_id,
                        "Preloaded multimodal config from tekken.json snapshot"
                    );
                }
                PreloadedMultimodal::PinnedHubConfig { revision, subdir } => {
                    app_context
                        .multimodal_config_registry
                        .register_pinned_hub_config(tokenizer_id.to_string(), revision, subdir);
                }
                PreloadedMultimodal::ConfigJsonOnly => {
                    app_context
                        .multimodal_config_registry
                        .register_config_json_only(tokenizer_id.to_string());
                }
            }
            tokenizer
        }
        Err(error) if trust_remote_code.is_some() && error.is::<ChatTemplateLoadError>() => {
            return Err(error.to_string())
        }
        Err(local_err) => {
            debug!(
                    "Local tokenizer load failed for source '{}', attempting to fetch from worker. Error: {:?}",
                    source, local_err
                );

            fetch_tokenizer_from_worker(app_context, tokenizer_id, model_id, chat_template)
                    .await
                    .map_err(|worker_err| {
                        format!(
                            "Failed to load tokenizer locally ({local_err}) and remotely from worker ({worker_err})"
                        )
                    })?
        }
    };

    Ok(with_optional_cache(base_tokenizer, cache_cfg))
}

enum PreloadedMultimodal {
    Config(Arc<MultimodalModelConfig>),
    PinnedHubConfig { revision: String, subdir: String },
    ConfigJsonOnly,
}

/// Load a tokenizer from a local or Hub source and prepare its multimodal
/// config registration state:
/// - for tekken-only checkpoints (`ModelConfigSource::TekkenFile`), derive the
///   multimodal config from that exact opened Tekken file (propagating errors
///   into worker fallback);
/// - for Hub checkpoints shipping `config.json` (at the root or a nested
///   subdirectory), carry the pinned `(revision, subdir)` so lazy `get_or_load`
///   resolves that exact revision rather than `refs/main`; a nested
///   subdirectory at a revision that is not a commit cannot be pinned, so it
///   fails here and registration tries the workers;
/// - for `ConfigJson` (a local `config.json`, which takes precedence over any
///   sibling `tekken.json`, or a Hub root `config.json` at a revision that is
///   not a commit) or `None`, record `ConfigJsonOnly` so lazy `get_or_load`
///   resolves `config.json` only and never derives from a `tekken.json`.
async fn load_from_source_with_multimodal(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
) -> anyhow::Result<(Arc<dyn Tokenizer>, PreloadedMultimodal)> {
    let loaded =
        load_from_source_with_config_source(source, chat_template, trust_remote_code).await?;
    let preloaded = match loaded.config_source {
        factory::ModelConfigSource::TekkenFile(tekken_path) => {
            PreloadedMultimodal::Config(Arc::new(
                on_the_pool(move || multimodal_config_from_tekken(&tekken_path))
                    .await
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "failed to derive multimodal config from tekken.json snapshot: {e}"
                        )
                    })?,
            ))
        }
        factory::ModelConfigSource::PinnedHubConfig { revision, subdir } => {
            // The lazy media load reads `snapshots/<revision>/<subdir>`: a nested config at a
            // revision that is not a commit cannot be pinned, so registration tries the workers.
            if !subdir.is_empty()
                && (revision.is_empty() || !revision.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                anyhow::bail!(
                    "Hub model '{source}' keeps its config in '{subdir}' at revision \
                     '{revision}', which is not a commit"
                );
            }
            PreloadedMultimodal::PinnedHubConfig { revision, subdir }
        }
        factory::ModelConfigSource::ConfigJson | factory::ModelConfigSource::None => {
            PreloadedMultimodal::ConfigJsonOnly
        }
    };
    Ok((loaded.tokenizer, preloaded))
}

/// [`tokenizer_shares`] rereads files to check for reuse, avoiding a second parse on a hit.
/// With remote code disabled (`None`), the factory skips Python renderer discovery.
#[cfg(test)]
async fn load_from_source(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    load_from_source_with_config_source(source, chat_template, trust_remote_code)
        .await
        .map(|loaded| loaded.tokenizer)
}

async fn load_from_source_with_config_source(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
) -> anyhow::Result<factory::LoadedTokenizer> {
    let read = {
        let (source, chat_template) = (source.to_owned(), chat_template.map(str::to_owned));
        move || FilesRead::of(&source, chat_template.as_deref())
    };
    let resolved: Arc<std::sync::Mutex<Option<factory::ModelConfigSource>>> =
        Arc::new(std::sync::Mutex::new(None));
    let resolved_in_closure = Arc::clone(&resolved);
    let tokenizer = tokenizer_shares::shares(trust_remote_code)
        .load(read, || async move {
            let loaded = match trust_remote_code {
                Some(trust) => {
                    factory::create_registered_tokenizer_with_config_source(
                        source,
                        chat_template,
                        trust,
                    )
                    .await?
                }
                None => {
                    factory::create_tokenizer_async_with_chat_template_and_config_source(
                        source,
                        chat_template,
                    )
                    .await?
                }
            };
            *resolved_in_closure
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(loaded.config_source);
            Ok::<_, anyhow::Error>(loaded.tokenizer)
        })
        .await?;
    let config_source = match resolved.lock().unwrap_or_else(|e| e.into_inner()).take() {
        Some(source) => source,
        None => factory::local_model_config_source(source),
    };
    Ok(factory::LoadedTokenizer {
        tokenizer,
        config_source,
    })
}

/// Look up vocabulary size by the outcome ID, which can differ from the requested ID
/// on a duplicate.
fn note_load_outcome(
    app_context: &AppContext,
    config: &TokenizerConfigRequest,
    outcome: &LoadOutcome,
) -> WorkflowResult<Option<usize>> {
    let name = &config.name;

    let vocab_size = app_context
        .tokenizer_registry
        .get_by_id(outcome.id())
        .map(|e| e.tokenizer.vocab_size());

    match outcome {
        LoadOutcome::Loaded { id } => {
            info!(
                "Successfully loaded tokenizer '{}' (id: {}) with vocab_size: {:?}",
                name, id, vocab_size
            );
            hint_response_template(app_context, name, id);
        }
        LoadOutcome::AlreadyExists { id } => {
            if config.fail_on_duplicate {
                return Err(WorkflowError::StepFailed {
                    step_id: StepId::new("load_tokenizer"),
                    message: format!("Tokenizer '{name}' already exists (id: {id})"),
                });
            }
            info!(
                "Tokenizer '{}' already exists (id: {}), skipping load",
                name, id
            );
        }
    }

    Ok(vocab_size)
}

fn with_optional_cache(
    tokenizer: Arc<dyn Tokenizer>,
    cache_cfg: Option<TokenizerCacheConfig>,
) -> Arc<dyn Tokenizer> {
    match cache_cfg {
        Some(cfg) if cfg.enable_l0 || cfg.enable_l1 => {
            let cache_config = CacheConfig {
                enable_l0: cfg.enable_l0,
                l0_max_entries: cfg.l0_max_entries,
                l0_max_memory: cfg.l0_max_memory,
                enable_l1: cfg.enable_l1,
                l1_max_memory: cfg.l1_max_memory,
            };
            Arc::new(CachedTokenizer::new(tokenizer, cache_config))
        }
        _ => tokenizer,
    }
}

/// With remote code disabled, use the blocking factory's `Readings::Released` rules
/// and skip marking the bundle as lacking Python modules.
fn load_tokenizer_from_bundle(
    bundle: &StreamBundle,
    chat_template_path: Option<&str>,
    trust_remote_code: bool,
) -> Result<(Arc<dyn Tokenizer>, Option<MultimodalModelConfig>), String> {
    tokenizer_bundle::with_extracted_bundle(bundle, |tokenizer_dir| {
        let tokenizer_path = tokenizer_dir.to_string_lossy().into_owned();
        info!(
            "Tokenizer extracted from temporary path: {}",
            tokenizer_path
        );

        let tokenizer = if trust_remote_code {
            factory::create_tokenizer_with_chat_template(&tokenizer_path, chat_template_path)
        } else {
            factory::create_tokenizer_with_chat_template_blocking(
                &tokenizer_path,
                chat_template_path,
            )
        }
        .map_err(|e| format!("tokenizer load failed: {e}"))?;
        if trust_remote_code {
            factory::note_worker_bundle(&*tokenizer, tokenizer_dir);
        }

        let mm_config = try_load_multimodal_config(tokenizer_dir)?;

        Ok((tokenizer, mm_config))
    })
    .map_err(|e| format!("bundle extraction/load failed: {e}"))
}

/// Preload multimodal config from an extracted tokenizer bundle: `config.json`
/// with optional preprocessor configs, or — when `config.json` is absent — a
/// Mistral3/Pixtral config (or no-spec empty config for a text-only checkpoint)
/// derived from `tekken.json`.
///
/// Returns `Ok(None)` when the bundle ships neither `config.json` nor
/// `tekken.json` (or `config.json` is unreadable/unparsable). Returns `Err`
/// when `tekken.json` fails multimodal derivation (such as a malformed `image`
/// or `multimodal` block) so `load_tokenizer_from_bundle` fails and worker
/// failover can try another worker.
fn try_load_multimodal_config(
    tokenizer_dir: &std::path::Path,
) -> Result<Option<MultimodalModelConfig>, String> {
    let config_path = tokenizer_dir.join("config.json");
    if !config_path.exists() {
        let tekken_path = tokenizer_dir.join("tekken.json");
        if tekken_path.exists() {
            return multimodal_config_from_tekken(&tekken_path)
                .map(Some)
                .map_err(|e| {
                    format!("failed to derive multimodal config from tekken.json in bundle: {e}")
                });
        }
        debug!("Bundle has no config.json; skipping multimodal config preload");
        return Ok(None);
    }

    let config_str = match std::fs::read_to_string(&config_path) {
        Ok(s) => s,
        Err(e) => {
            warn!("Failed to read config.json from bundle: {e}");
            return Ok(None);
        }
    };
    let config: serde_json::Value = match serde_json::from_str(&config_str) {
        Ok(v) => v,
        Err(e) => {
            warn!("Failed to parse config.json from bundle: {e}");
            return Ok(None);
        }
    };

    let preprocessor_config = load_image_preprocessor_config(tokenizer_dir).unwrap_or_else(|| {
        debug!("No image preprocessor config in bundle; using defaults");
        llm_multimodal::PreProcessorConfig::default()
    });
    let video_preprocessor_config = load_video_preprocessor_config(tokenizer_dir);

    Ok(Some(MultimodalModelConfig::new(
        config,
        preprocessor_config,
        video_preprocessor_config,
    )))
}

#[derive(PartialEq, Eq, Hash)]
struct TokenizerWorkerKey {
    base_url: String,
    runtime: RuntimeType,
    dial_auth: Result<Option<Arc<str>>, ()>,
}

fn tokenizer_worker_key(worker: &dyn Worker) -> TokenizerWorkerKey {
    let dial_auth = if is_tls_policy_current(worker) {
        EngineDial::for_worker(worker)
            .map(|dial| dial.shared_api_key().cloned())
            .map_err(|_| ())
    } else {
        Err(())
    };
    TokenizerWorkerKey {
        base_url: worker.base_url().to_owned(),
        runtime: worker.metadata().spec.runtime_type,
        dial_auth,
    }
}

/// Lists the model's ready gRPC workers, then its pending ones, deduplicated by engine `base_url`,
/// runtime, and effective dial authentication (all identically configured DP ranks of one engine
/// dial the same address with a rankless `GetTokenizer` request).
/// A newly registered worker can serve its tokenizer before health checks promote it.
fn tokenizer_workers(registry: &WorkerRegistry, model_id: &str) -> Vec<Arc<dyn Worker>> {
    let mut ready = Vec::new();
    let mut pending = Vec::new();
    for worker in registry.get_by_model(model_id).iter() {
        if *worker.connection_mode() != ConnectionMode::Grpc {
            continue;
        }
        match worker.status() {
            WorkerStatus::Ready => ready.push(Arc::clone(worker)),
            WorkerStatus::Pending => pending.push(Arc::clone(worker)),
            WorkerStatus::NotReady | WorkerStatus::Failed | WorkerStatus::Draining => {}
        }
    }
    ready.extend(pending);
    let mut seen = HashSet::new();
    ready.retain(|worker| seen.insert(tokenizer_worker_key(worker.as_ref())));
    ready
}

async fn fetch_tokenizer_from_worker(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let workers = tokenizer_workers(&app_context.worker_registry, model_id);

    if workers.is_empty() {
        return Err(format!(
            "No ready or pending gRPC worker available to fetch tokenizer for model '{model_id}'"
        ));
    }

    // A failed job retains its error. Keep just the first failure to bound its size.
    // For bundle installation errors, warn only on the first per fetch for the same reason.
    let mut first_failure: Option<String> = None;
    let mut load_warned = false;
    let mut keep_first = |failure: String| {
        if first_failure.is_none() {
            first_failure = Some(failure);
        } else {
            debug!("Tokenizer fetch for model '{model_id}' failed on a further worker: {failure}");
        }
    };
    let worker_count = workers.len();

    for worker in workers {
        let runtime = worker.metadata().spec.runtime_type;
        info!(
            "Fetching tokenizer from worker: {} (runtime: {})",
            worker.redacted_url(),
            runtime
        );

        let bundle = match fetch_bundle(worker.as_ref()).await {
            Ok(bundle) => bundle,
            Err(failure) => {
                keep_first(failure);
                continue;
            }
        };

        match install_bundle(
            app_context,
            tokenizer_id,
            model_id,
            bundle,
            chat_template_path,
        )
        .await
        {
            Ok(tokenizer) => return Ok(tokenizer),
            Err(e) => {
                let failure = format!("worker {} (runtime: {runtime}) {e}", worker.redacted_url());
                if !load_warned {
                    load_warned = true;
                    warn!("Tokenizer fetch for model '{model_id}': {failure}");
                }
                keep_first(failure);
            }
        };
    }

    let first_failure = first_failure.unwrap_or_default();
    Err(format!(
        "Failed to fetch tokenizer for model '{model_id}' from {worker_count} ready or pending gRPC worker(s), first failure: {first_failure}"
    ))
}

async fn fetch_bundle(worker: &dyn Worker) -> Result<StreamBundle, String> {
    let runtime = worker.metadata().spec.runtime_type;

    let backend_client = match get_backend_client(worker).await {
        Ok(Some(client)) => client,
        Ok(None) => {
            return Err(format!(
                "worker {} (runtime: {runtime}) does not provide a gRPC client",
                worker.redacted_url(),
            ));
        }
        Err(e) => {
            return Err(format!(
                "failed to create gRPC client for worker {} (runtime: {runtime}): {e}",
                worker.redacted_url(),
            ));
        }
    };

    let bundle = backend_client.get_tokenizer().await.map_err(|e| {
        let is_unimplemented = e
            .downcast_ref::<tonic::Status>()
            .is_some_and(|s| s.code() == tonic::Code::Unimplemented);
        if is_unimplemented {
            debug!(
                "Worker {} (runtime: {}) does not support GetTokenizer",
                worker.redacted_url(),
                runtime
            );
        } else {
            warn!(
                "Worker {} (runtime: {}) get_tokenizer failed: {}",
                worker.redacted_url(),
                runtime,
                e
            );
        }
        format!(
            "worker {} (runtime: {runtime}) get_tokenizer failed: {e}",
            worker.redacted_url(),
        )
    })?;
    debug!(
        "Tokenizer bundle validation passed for worker {}",
        worker.redacted_url()
    );

    Ok(bundle)
}

/// Unpack and parse on the blocking pool, as for local sources. Register any multimodal
/// configuration under the tokenizer ID.
async fn install_bundle(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    bundle: StreamBundle,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let chat_template_path = chat_template_path.map(str::to_owned);
    let trust_remote_code = app_context.router_config.trust_remote_code;
    let (tokenizer, mm_config) = on_the_pool(move || {
        load_tokenizer_from_bundle(&bundle, chat_template_path.as_deref(), trust_remote_code)
    })
    .await?;
    match mm_config {
        Some(cfg) => {
            app_context
                .multimodal_config_registry
                .insert(tokenizer_id.to_string(), Arc::new(cfg));
            info!(
                tokenizer_id = %tokenizer_id,
                tokenizer_name = %model_id,
                "Preloaded multimodal config from GetTokenizer bundle"
            );
        }
        None => {
            app_context
                .multimodal_config_registry
                .register_config_json_only(tokenizer_id.to_string());
        }
    }
    Ok(tokenizer)
}

/// Propagate a panic to the caller so the engine ends the attempt without retrying.
async fn on_the_pool<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|ended| std::panic::resume_unwind(ended.into_panic()))
}

/// `routers::grpc::regular::symphony` reads with the `response_template` table only for `hf`.
/// Hint once per new registration if it ships the template and neither parser flag names `hf`.
fn hint_response_template(app_context: &AppContext, model: &str, tokenizer_id: &str) {
    let ships_template = app_context
        .tokenizer_registry
        .get_by_id(tokenizer_id)
        .is_some_and(|entry| entry.tokenizer.response_template().is_some());
    let names_template = [
        &app_context.configured_tool_parser,
        &app_context.configured_reasoning_parser,
    ]
    .into_iter()
    .flatten()
    .any(|name| name.trim().eq_ignore_ascii_case(TEMPLATE_PARSER));
    if ships_template && !names_template {
        info!(
            model,
            "the tokenizer ships a response_template; --tool-call-parser {TEMPLATE_PARSER} and \
             --reasoning-parser {TEMPLATE_PARSER} read with it"
        );
    }
}

/// Retry for network and I/O failures.
pub fn create_tokenizer_registration_workflow() -> WorkflowDefinition<TokenizerWorkflowData> {
    WorkflowDefinition::new("tokenizer_registration", "Tokenizer Registration").add_step(
        StepDefinition::new(
            "load_tokenizer",
            "Load Tokenizer",
            Arc::new(LoadTokenizerStep),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::from_secs(2)),
        })
        .with_timeout(Duration::from_secs(300)) // 5 min for HuggingFace downloads
        .with_failure_action(FailureAction::FailWorkflow),
    )
}

pub fn create_tokenizer_workflow_data(
    config: TokenizerConfigRequest,
    app_context: Arc<AppContext>,
) -> TokenizerWorkflowData {
    TokenizerWorkflowData {
        config,
        vocab_size: None,
        app_context: Some(app_context),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/tokenizer_registration/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../../tests/unit/workflow/tokenizer_registration/tests.rs"]
mod tests;
