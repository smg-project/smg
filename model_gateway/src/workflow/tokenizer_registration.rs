//! Startup, worker registration and API requests should use this workflow so validation,
//! deduplication and caching agree.

use std::{future::Future, sync::Arc, time::Duration};

use async_trait::async_trait;
use dashmap::DashMap;
use llm_tokenizer::{
    cache::{CacheConfig, CachedTokenizer},
    chat_template::ChatTemplateLoadError,
    factory,
    registry::{LoadOutcome, TokenizerRegistry},
    traits::{ChatRenderer, Tokenizer},
};
use openai_protocol::profile::ProviderProfile;
use serde::{Deserialize, Serialize};
use smg_grpc_client::{tokenizer_bundle, tokenizer_bundle::StreamBundle};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    worker::WorkerStatus,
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
            checkpoint_contract,
            multimodal::{
                load_image_preprocessor_config, load_video_preprocessor_config,
                MultimodalModelConfig,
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

    fn is_retryable(&self, error: &WorkflowError) -> bool {
        !matches!(
            error,
            WorkflowError::StepFailed { message, .. } if message.starts_with(ChatRendererRefused::PREFIX)
        )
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
    let local_err = match load_from_source(
        source,
        chat_template,
        trust_remote_code,
        config.chat_renderer,
    )
    .await
    {
        Ok(tokenizer) => return Ok(with_optional_cache(tokenizer, cache_cfg)),
        Err(error) if trust_remote_code.is_some() && error.is::<ChatTemplateLoadError>() => {
            return Err(error.to_string())
        }
        Err(error) => error,
    };
    // One list of the model's workers decides whether a refusal stands and is
    // the list the fetch tries, so a worker that leaves in between cannot turn
    // the refusal into a failed fetch of no worker.
    let workers = tokenizer_workers(&app_context.worker_registry, model_id);
    let base_tokenizer = workers_after_local(source, local_err, workers, |workers| {
        fetch_tokenizer_from_worker(app_context, workers, tokenizer_id, model_id, chat_template)
    })
    .await?;

    Ok(with_optional_cache(base_tokenizer, cache_cfg))
}

/// After the local load failed with `local_err`, the tokenizer of the first
/// of `workers` whose bundle installs (`fetch`). A local checkpoint the
/// `--chat-renderer` choice refuses gives way to the workers' bundles too,
/// rendered under the same choice: a worker exports the files it holds, so
/// its bundle may carry what the local directory lacks (a chat template,
/// under `template`). The refusal stands, typed so the step does not retry
/// it, when `workers` is empty or every worker's bundle is refused as well
/// ([`first_installed`]); beside a worker that failed for another reason the
/// load fails naming both attempts ([`fallback_failure`]), and is retried.
async fn workers_after_local<W, Fut>(
    source: &str,
    local_err: anyhow::Error,
    workers: Vec<W>,
    fetch: impl FnOnce(Vec<W>) -> Fut,
) -> Result<Arc<dyn Tokenizer>, String>
where
    Fut: Future<Output = anyhow::Result<Arc<dyn Tokenizer>>>,
{
    if workers.is_empty() && local_err.is::<ChatRendererRefused>() {
        return Err(local_err.to_string());
    }
    // A refusal is a configuration mismatch, and a worker's bundle replaces
    // the source's files whole, so the operator hears of it.
    if local_err.is::<ChatRendererRefused>() {
        warn!(
            "Local tokenizer source '{source}' refused ({local_err}); trying the gRPC workers' tokenizer bundles"
        );
    } else {
        debug!(
            "Local tokenizer load failed for source '{}', attempting to fetch from worker. Error: {:?}",
            source, local_err
        );
    }
    fetch(workers)
        .await
        .map_err(|worker_err| fallback_failure(&local_err, worker_err))
}

/// The failure of a load that fell back to the workers: workers whose every
/// bundle the `--chat-renderer` choice refuses fail with the refusal alone,
/// so the step does not retry it; any other failure names both attempts.
fn fallback_failure(local_err: &anyhow::Error, worker_err: anyhow::Error) -> String {
    if worker_err.is::<ChatRendererRefused>() {
        return worker_err.to_string();
    }
    format!(
        "Failed to load tokenizer locally ({local_err}) and remotely from worker ({worker_err})"
    )
}

/// [`tokenizer_shares`] rereads files to check for reuse, avoiding a second parse on a hit.
/// A tokenizer is shared only within one `--chat-renderer` choice, which the load selects.
/// With remote code disabled (`None`), the factory skips Python renderer discovery.
async fn load_from_source(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
    chat_renderer: ChatRenderer,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    let read = {
        let (source, chat_template) = (source.to_owned(), chat_template.map(str::to_owned));
        move || {
            FilesRead::of(&source, chat_template.as_deref())
                .map(|files| files.rendered_by(chat_renderer))
        }
    };
    tokenizer_shares::shares(trust_remote_code)
        .load(read, || async move {
            let tokenizer = match trust_remote_code {
                Some(trust) => {
                    factory::create_registered_tokenizer(source, chat_template, trust).await
                }
                None => {
                    factory::create_tokenizer_async_with_chat_template(source, chat_template).await
                }
            }?;
            select_chat_renderer(tokenizer, chat_renderer)
        })
        .await
}

/// Look up vocabulary size by the outcome ID, which can differ from the requested ID
/// on a duplicate, and give the name the contract of the checkpoint it holds now.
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
    note_checkpoint_contract(&app_context.tokenizer_registry, name);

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

/// Bring this registry's hold on the provider contract recorded for `name` in line with the
/// tokenizer registered under it now ([`checkpoint_contract`]), read while the registry holds the
/// name's publication (`TokenizerRegistry::with_entry_of`): a load, replacement or removal of the
/// name waits for the write. Every load, release and removal of a name calls this after its
/// change, so the hold ends as the name's last tokenizer says, whatever order the calls run in: a
/// delayed call reads the tokenizer that replaced the one it was called for, and a name with none
/// left lets go. Another router of the process that holds the name keeps it; the first holder's
/// contract decides. A name that selects a vendor contract of its own, and one a configured alias
/// gave a contract, keep theirs ([`ProviderProfile::register_checkpoint_contract`]).
pub(crate) fn note_checkpoint_contract(registry: &TokenizerRegistry, name: &str) {
    let (changed, family) = registry.with_entry_of(name, |entry| {
        let family = entry.and_then(|entry| entry.tokenizer.checkpoint_family());
        let contract = entry.map(|_| checkpoint_contract(family));
        let changed =
            ProviderProfile::register_checkpoint_contract(name, registry.instance_id(), contract);
        (changed, family)
    });
    if changed {
        info!(
            model = %name,
            ?family,
            profile = ?ProviderProfile::for_model(name),
            "the model's provider contract follows its checkpoint"
        );
    }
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

        let mm_config = try_load_multimodal_config(tokenizer_dir);

        Ok((tokenizer, mm_config))
    })
    .map_err(|e| format!("bundle extraction/load failed: {e}"))
}

/// Return `None` only if `config.json` is missing, unreadable or fails to parse as JSON.
/// Image processors supply model-specific defaults, so `preprocessor_config.json` is optional.
fn try_load_multimodal_config(tokenizer_dir: &std::path::Path) -> Option<MultimodalModelConfig> {
    let config_path = tokenizer_dir.join("config.json");
    if !config_path.exists() {
        debug!("Bundle has no config.json; skipping multimodal config preload");
        return None;
    }

    let config_str = match std::fs::read_to_string(&config_path) {
        Ok(s) => s,
        Err(e) => {
            warn!("Failed to read config.json from bundle: {e}");
            return None;
        }
    };
    let config: serde_json::Value = match serde_json::from_str(&config_str) {
        Ok(v) => v,
        Err(e) => {
            warn!("Failed to parse config.json from bundle: {e}");
            return None;
        }
    };

    let preprocessor_config = load_image_preprocessor_config(tokenizer_dir).unwrap_or_else(|| {
        debug!("No image preprocessor config in bundle; using defaults");
        llm_multimodal::PreProcessorConfig::default()
    });
    let video_preprocessor_config = load_video_preprocessor_config(tokenizer_dir);

    Some(MultimodalModelConfig::new(
        config,
        preprocessor_config,
        video_preprocessor_config,
    ))
}

/// Lists the model's ready gRPC workers, then its pending ones. A newly
/// registered worker can serve its tokenizer before health checks promote it.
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
    ready
}

/// The tokenizer of the first of `workers` (the model's, from
/// [`tokenizer_workers`]) whose bundle installs.
async fn fetch_tokenizer_from_worker(
    app_context: &AppContext,
    workers: Vec<Arc<dyn Worker>>,
    tokenizer_id: &str,
    model_id: &str,
    chat_template_path: Option<&str>,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    if workers.is_empty() {
        return Err(anyhow::anyhow!(
            "No ready or pending gRPC worker available to fetch tokenizer for model '{model_id}'"
        ));
    }

    first_installed(
        model_id,
        workers,
        |worker| {
            format!(
                "worker {} (runtime: {})",
                worker.redacted_url(),
                worker.metadata().spec.runtime_type
            )
        },
        |worker| async move {
            info!(
                "Fetching tokenizer from worker: {} (runtime: {})",
                worker.redacted_url(),
                worker.metadata().spec.runtime_type
            );
            let bundle = fetch_bundle(worker.as_ref())
                .await
                .map_err(WorkerFailure::Fetch)?;
            install_bundle(
                app_context,
                tokenizer_id,
                model_id,
                bundle,
                chat_template_path,
            )
            .await
            .map_err(WorkerFailure::Install)
        },
    )
    .await
}

/// Why a worker handed over no tokenizer: its bundle was not fetched (the
/// message names the worker), or it did not install.
enum WorkerFailure {
    Fetch(String),
    Install(anyhow::Error),
}

/// The tokenizer of the first of `workers` whose bundle installs, each tried
/// in turn by `install` and named by `name` in the failures. A bundle the
/// `--chat-renderer` choice refuses does not stop the others: a worker
/// exports the files it holds, so another's bundle may carry what this one's
/// lacks (a chat template, under `template`). When every worker's bundle is
/// refused, the first refusal is the error, typed, so the step does not
/// retry it; otherwise the first failure, which the step retries, as a
/// retry may reach a worker that failed for another reason.
async fn first_installed<W, F, Fut>(
    model_id: &str,
    workers: Vec<W>,
    name: impl Fn(&W) -> String,
    mut install: F,
) -> anyhow::Result<Arc<dyn Tokenizer>>
where
    F: FnMut(W) -> Fut,
    Fut: Future<Output = Result<Arc<dyn Tokenizer>, WorkerFailure>>,
{
    let worker_count = workers.len();
    // A failed job retains its error. Keep just the first failure to bound its size.
    // For bundle installation errors, warn only on the first per fetch for the same reason.
    let mut first_failure: Option<String> = None;
    let mut refused: Option<anyhow::Error> = None;
    let mut every_one_refused = true;
    let mut load_warned = false;
    for worker in workers {
        let named = name(&worker);
        let failure = match install(worker).await {
            Ok(tokenizer) => return Ok(tokenizer),
            Err(WorkerFailure::Fetch(failure)) => {
                every_one_refused = false;
                failure
            }
            Err(WorkerFailure::Install(error)) => {
                let failure = format!("{named} {error}");
                if !load_warned {
                    load_warned = true;
                    warn!("Tokenizer fetch for model '{model_id}': {failure}");
                }
                if !error.is::<ChatRendererRefused>() {
                    every_one_refused = false;
                } else if refused.is_none() {
                    refused = Some(error);
                }
                failure
            }
        };
        if first_failure.is_none() {
            first_failure = Some(failure);
        } else {
            debug!("Tokenizer fetch for model '{model_id}' failed on a further worker: {failure}");
        }
    }

    if let Some(refused) = refused.filter(|_| every_one_refused) {
        return Err(refused);
    }
    let first_failure = first_failure.unwrap_or_default();
    Err(anyhow::anyhow!(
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
/// configuration under the tokenizer ID. A refusal of the `--chat-renderer` choice comes
/// back as the typed [`ChatRendererRefused`].
async fn install_bundle(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    bundle: StreamBundle,
    chat_template_path: Option<&str>,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    let chat_template_path = chat_template_path.map(str::to_owned);
    let trust_remote_code = app_context.router_config.trust_remote_code;
    let (tokenizer, mm_config) = on_the_pool(move || {
        load_tokenizer_from_bundle(&bundle, chat_template_path.as_deref(), trust_remote_code)
    })
    .await
    .map_err(anyhow::Error::msg)?;
    let tokenizer = select_chat_renderer(tokenizer, app_context.router_config.chat_renderer)?;
    if let Some(cfg) = mm_config {
        app_context
            .multimodal_config_registry
            .insert(tokenizer_id.to_string(), Arc::new(cfg));
        info!(
            tokenizer_id = %tokenizer_id,
            tokenizer_name = %model_id,
            "Preloaded multimodal config from GetTokenizer bundle"
        );
    }
    Ok(tokenizer)
}

/// The operator's `--chat-renderer` on a tokenizer just loaded, before it is
/// shared or cached: `auto` keeps what the load picked; another choice needs
/// the only handle on it, which a fresh load is.
fn select_chat_renderer(
    mut tokenizer: Arc<dyn Tokenizer>,
    chat_renderer: ChatRenderer,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    if chat_renderer != ChatRenderer::Auto {
        let refused = |reason: String| ChatRendererRefused {
            chat_renderer,
            reason,
        };
        Arc::get_mut(&mut tokenizer)
            .ok_or_else(|| refused("the loaded tokenizer is shared".to_string()))?
            .select_chat_renderer(chat_renderer)
            .map_err(|error| refused(format!("{error:#}")))?;
    }
    Ok(tokenizer)
}

/// The operator's `--chat-renderer` refused for a checkpoint: a configuration
/// error that no retry can mend, though another source of the checkpoint (a
/// worker's bundle) may carry what this one lacks.
#[derive(Debug, thiserror::Error)]
#[error("--chat-renderer {chat_renderer}: {reason}")]
struct ChatRendererRefused {
    chat_renderer: ChatRenderer,
    reason: String,
}

impl ChatRendererRefused {
    /// How every refusal's message begins, so the step's retry rule can tell
    /// it from a load that may succeed on another attempt.
    const PREFIX: &'static str = "--chat-renderer ";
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
