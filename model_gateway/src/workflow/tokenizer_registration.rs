//! Startup, worker registration and API requests should use this workflow so validation,
//! deduplication and caching agree.

use std::{collections::HashSet, sync::Arc, time::Duration};

use async_trait::async_trait;
use dashmap::DashMap;
use llm_tokenizer::{
    cache::{CacheConfig, CachedTokenizer},
    chat_template::{
        load_chat_template_from_file, ChatTemplateLoadError, ChatTemplateMarkingError,
        ChatTemplateProcessor,
    },
    factory,
    registry::{LoadOutcome, TokenizerRegistry},
    traits::Tokenizer,
};
use serde::{Deserialize, Serialize};
use smg_grpc_client::{channel, tokenizer_bundle, tokenizer_bundle::StreamBundle};
use smg_worker::{
    connection::http_client::STALE_POOL_TLS_POLICY,
    identity::{
        basic::{is_tls_policy_current, ConnectionMode, RuntimeType, Worker},
        error::WorkerError,
    },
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
    worker_events::registered_by_no_workflow,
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
                MultimodalModelConfig,
            },
        },
    },
    workflow::steps::local::{submit_tokenizer_job::worker_chat_template, ReleaseTokenizerStep},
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
        let deadline = tokio::time::Instant::now() + LOAD_STEP_TIMEOUT;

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
                        for_worker,
                        deadline,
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
/// With remote code enabled, a `ChatTemplateLoadError` or `ChatTemplateMarkingError` skips the
/// fallback even for an untrusted registration source.
#[expect(clippy::too_many_arguments, reason = "internal step loader")]
async fn load_tokenizer(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    source: &str,
    chat_template: Option<&str>,
    cache_cfg: Option<TokenizerCacheConfig>,
    for_worker: bool,
    deadline: tokio::time::Instant,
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
    let base_tokenizer = match load_from_source(source, chat_template, trust_remote_code).await {
        Ok(tok) => tok,
        Err(error)
            if trust_remote_code.is_some()
                && (error.is::<ChatTemplateLoadError>()
                    || error.is::<ChatTemplateMarkingError>()) =>
        {
            return Err(error.to_string())
        }
        Err(local_err) => {
            debug!(
                    "Local tokenizer load failed for source '{}', attempting to fetch from worker. Error: {:?}",
                    source, local_err
                );

            fetch_tokenizer_from_worker(app_context, tokenizer_id, model_id, chat_template, for_worker, deadline)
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

/// [`tokenizer_shares`] rereads files to check for reuse, avoiding a second parse on a hit.
/// With remote code disabled (`None`), the factory skips Python renderer discovery.
async fn load_from_source(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    let read = {
        let (source, chat_template) = (source.to_owned(), chat_template.map(str::to_owned));
        move || FilesRead::of(&source, chat_template.as_deref())
    };
    tokenizer_shares::shares(trust_remote_code)
        .load(read, || async move {
            match trust_remote_code {
                Some(trust) => {
                    factory::create_registered_tokenizer(source, chat_template, trust).await
                }
                None => {
                    factory::create_tokenizer_async_with_chat_template(source, chat_template).await
                }
            }
        })
        .await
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

type BundleLoad = Result<(Arc<dyn Tokenizer>, Option<MultimodalModelConfig>), (String, bool)>;

/// With remote code disabled, use the blocking factory's `Readings::Released` rules
/// and skip marking the bundle as lacking Python modules.
fn load_tokenizer_from_bundle(
    bundle: &StreamBundle,
    chat_template_path: Option<&str>,
    trust_remote_code: bool,
) -> BundleLoad {
    let mut template_err = false;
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
        .map_err(|e| {
            template_err = e.is::<ChatTemplateLoadError>();
            format!("tokenizer load failed: {e}")
        })?;
        if trust_remote_code {
            factory::note_worker_bundle(&*tokenizer, tokenizer_dir);
        }

        let mm_config = try_load_multimodal_config(tokenizer_dir);

        Ok((tokenizer, mm_config))
    })
    .map_err(|e| (format!("bundle extraction/load failed: {e}"), template_err))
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

#[derive(Clone, PartialEq, Eq, Hash)]
struct TokenizerWorkerKey {
    base_url: String,
    runtime: RuntimeType,
    dial_auth: Result<Option<Arc<str>>, ()>,
}

/// Stays the same when the pool's TLS policy changes, unlike [`tokenizer_worker_key`]:
/// [`BundleCache`] counts candidates by it and checks the policy per candidate.
fn engine_identity(worker: &dyn Worker) -> TokenizerWorkerKey {
    let dial_auth = EngineDial::for_worker(worker)
        .map(|dial| dial.shared_api_key().cloned())
        .map_err(|_| ());
    TokenizerWorkerKey {
        base_url: worker.base_url().to_owned(),
        runtime: worker.metadata().spec.runtime_type,
        dial_auth,
    }
}

fn tokenizer_worker_key(worker: &dyn Worker) -> TokenizerWorkerKey {
    let mut key = engine_identity(worker);
    if !is_tls_policy_current(worker) {
        key.dial_auth = Err(());
    }
    key
}

const LOAD_STEP_TIMEOUT: Duration = Duration::from_secs(300);
const FALLBACK_PUBLISH_MARGIN: Duration = Duration::from_secs(5);

/// Lists the model's ready gRPC workers, then its pending ones.
/// A newly registered worker can serve its tokenizer before health checks promote it.
fn grpc_workers(registry: &WorkerRegistry, model_id: &str) -> Vec<Arc<dyn Worker>> {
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

/// Deduplicates [`grpc_workers`] by engine `base_url`, runtime, and effective dial authentication.
fn tokenizer_workers(registry: &WorkerRegistry, model_id: &str) -> Vec<Arc<dyn Worker>> {
    let mut ready = grpc_workers(registry, model_id);
    let mut seen = HashSet::new();
    ready.retain(|worker| seen.insert(tokenizer_worker_key(worker.as_ref())));
    ready
}

async fn supplier_chat_template(
    app_context: &AppContext,
    worker: &dyn Worker,
    imported: bool,
    model_id: &str,
) -> Option<String> {
    let models = &worker.metadata().spec.models;
    let card = models
        .all()
        .iter()
        .find(|card| card.id == model_id)
        .or_else(|| models.find(model_id))
        .and_then(|card| card.chat_template.clone());
    worker_chat_template(app_context, card, imported).await
}

fn defer_bundle(tokenizer: &dyn Tokenizer, job_names_template: bool) -> Option<String> {
    use llm_tokenizer::chat_template::{ChatTemplateParams, TemplateFailure};

    let messages = [serde_json::json!({"role": "user", "content": "probe"})];
    let params = ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };
    let Err(err) = tokenizer.apply_chat_template(&messages, params) else {
        return None;
    };
    let msg = err.to_string();
    let defer = TemplateFailure::is(&err)
        || (job_names_template
            && (msg.starts_with("The model has no chat template")
                || msg.starts_with("Chat template not supported")));
    defer.then_some(msg)
}

async fn validate_job_template(path: &str) -> Result<(), String> {
    let owned = path.to_owned();
    on_the_pool(move || {
        load_chat_template_from_file(&owned)?
            .map(ChatTemplateProcessor::new)
            .transpose()?;
        Ok::<_, anyhow::Error>(())
    })
    .await
    .map_err(|e| format!("chat template '{path}': {e}"))
}

async fn with_deadline<T>(
    limit: Option<tokio::time::Instant>,
    fut: impl std::future::Future<Output = T>,
) -> Option<T> {
    match limit {
        Some(deadline) => tokio::time::timeout_at(deadline, fut).await.ok(),
        None => Some(fut.await),
    }
}

type FetchedBundle = (
    TokenizerWorkerKey,
    Result<Arc<StreamBundle>, Option<String>>,
);

struct BundleCache {
    remaining: std::collections::HashMap<TokenizerWorkerKey, usize>,
    entries: std::collections::HashMap<TokenizerWorkerKey, Option<Arc<StreamBundle>>>,
    tried_engines: HashSet<TokenizerWorkerKey>,
}

impl BundleCache {
    fn for_workers(workers: &[(Arc<dyn Worker>, bool)]) -> Self {
        let mut remaining: std::collections::HashMap<TokenizerWorkerKey, usize> =
            Default::default();
        for (worker, _) in workers {
            *remaining
                .entry(engine_identity(worker.as_ref()))
                .or_insert(0) += 1;
        }
        Self {
            remaining,
            entries: Default::default(),
            tried_engines: HashSet::new(),
        }
    }

    fn take(
        &mut self,
        key: &TokenizerWorkerKey,
        tls: bool,
    ) -> (Option<Option<Arc<StreamBundle>>>, bool) {
        let keep = self.remaining.get_mut(key).is_some_and(|n| {
            *n = n.saturating_sub(1);
            *n > 0
        });
        if !keep {
            let removed = self.entries.remove(key);
            return (tls.then_some(removed).flatten(), false);
        }
        (tls.then(|| self.entries.get(key).cloned()).flatten(), true)
    }

    fn record(
        &mut self,
        key: TokenizerWorkerKey,
        cacheable: bool,
        bundle: Option<Arc<StreamBundle>>,
        keep: bool,
    ) {
        self.tried_engines.insert(key.clone());
        if keep && cacheable {
            match bundle {
                Some(bundle) => {
                    self.entries.insert(key, Some(bundle));
                }
                None => {
                    self.entries.entry(key).or_insert(None);
                }
            }
        }
    }

    async fn fetch_for(
        &mut self,
        worker: &dyn Worker,
        deadline: Option<tokio::time::Instant>,
    ) -> Option<FetchedBundle> {
        let key = engine_identity(worker);
        let tls = is_tls_policy_current(worker);
        match self.take(&key, tls) {
            (Some(Some(cached)), _) => Some((key, Ok(cached))),
            (Some(None), _) => Some((key, Err(None))),
            (None, keep) => {
                let runtime = worker.metadata().spec.runtime_type;
                info!(
                    "Fetching tokenizer from worker: {} (runtime: {})",
                    worker.redacted_url(),
                    runtime
                );
                let fetched = with_deadline(deadline, fetch_bundle(worker)).await?;
                let (cacheable, result) = match fetched {
                    Ok(bundle) => (true, Ok(Arc::new(bundle))),
                    Err((failure, policy_refusal)) => (
                        !policy_refusal && tls && is_tls_policy_current(worker),
                        Err(failure),
                    ),
                };
                self.record(key.clone(), cacheable, result.as_ref().ok().cloned(), keep);
                Some((key, result.map_err(Some)))
            }
        }
    }
}

fn supplier_candidates(
    app_context: &AppContext,
    model_id: &str,
    for_worker: bool,
) -> Vec<(Arc<dyn Worker>, bool)> {
    let registry = &app_context.worker_registry;
    if !for_worker {
        return tokenizer_workers(registry, model_id)
            .into_iter()
            .map(|w| (w, false))
            .collect();
    }
    grpc_workers(registry, model_id)
        .into_iter()
        .filter_map(|w| {
            let id = registry.get_id_by_url(w.url())?;
            (0..2)
                .find_map(|_| {
                    registry.apply_if_revision(&id, w.revision(), |live| {
                        let origin = Arc::ptr_eq(live, &w)
                            .then(|| registered_by_no_workflow(app_context, &id));
                        (origin, None)
                    })
                })
                .and_then(|(origin, _)| origin.map(|imported| (w, imported)))
        })
        .collect()
}

fn warn_deferred_fallback(
    model_id: &str,
    reason: &str,
    first_failure: Option<&str>,
    untried: usize,
) {
    let failure = first_failure.unwrap_or("none");
    let stopped = if untried > 0 {
        format!("; search stopped at the step deadline with {untried} candidate(s) unfinished")
    } else {
        String::new()
    };
    warn!(
        "Tokenizer for model '{model_id}' registered with no chat template that renders \
         ({reason}){stopped} (first failure: {failure})"
    );
}

async fn fetch_tokenizer_from_worker(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    chat_template_path: Option<&str>,
    for_worker: bool,
    deadline: tokio::time::Instant,
) -> Result<Arc<dyn Tokenizer>, String> {
    let trust_remote_code = app_context.router_config.trust_remote_code;
    if let Some(path) = chat_template_path.filter(|_| for_worker && trust_remote_code) {
        validate_job_template(path).await?;
    }
    let workers = supplier_candidates(app_context, model_id, for_worker);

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
    let mut bundles = BundleCache::for_workers(&workers);
    let mut tried = HashSet::new();
    let job_names_template = chat_template_path.is_some();
    let fallback_deadline = deadline
        .checked_sub(FALLBACK_PUBLISH_MARGIN)
        .unwrap_or(deadline);
    let total_candidates = workers.len();
    let mut deferred = None;
    let mut deadline_untried = 0usize;

    for (idx, (worker, imported)) in workers.into_iter().enumerate() {
        if deferred.is_some() && tokio::time::Instant::now() >= fallback_deadline {
            deadline_untried = total_candidates - idx;
            break;
        }
        let runtime = worker.metadata().spec.runtime_type;
        let limit = deferred.is_some().then_some(fallback_deadline);
        let (key, bundle) = match bundles.fetch_for(worker.as_ref(), limit).await {
            Some((key, Ok(bundle))) => (key, bundle),
            Some((_, Err(failure))) => {
                if let Some(failure) = failure {
                    keep_first(failure);
                }
                continue;
            }
            None => {
                deadline_untried = total_candidates - idx;
                break;
            }
        };

        let own;
        let effective = if for_worker {
            own = supplier_chat_template(app_context, worker.as_ref(), imported, model_id).await;
            if !tried.insert((key, own.clone())) {
                continue;
            }
            own.as_deref()
        } else {
            chat_template_path
        };

        let Some(installed) =
            with_deadline(limit, install_bundle(app_context, bundle, effective)).await
        else {
            deadline_untried = total_candidates - idx;
            break;
        };
        let tpl = effective.unwrap_or("none");
        match installed {
            Ok((tok, mm)) => {
                if let Some(reason) = for_worker
                    .then(|| defer_bundle(tok.as_ref(), job_names_template))
                    .flatten()
                {
                    deferred.get_or_insert_with(|| {
                        let desc = format!(
                            "worker {} (chat template: {tpl}): {reason}",
                            worker.redacted_url()
                        );
                        (tok, mm, desc)
                    });
                } else {
                    register_mm_config(app_context, tokenizer_id, model_id, mm);
                    return Ok(tok);
                }
            }
            Err((e, template_err)) => {
                let failure = format!(
                    "worker {} (runtime: {runtime}, chat template: {tpl}) {e}",
                    worker.redacted_url()
                );
                if for_worker
                    && trust_remote_code
                    && template_err
                    && job_names_template
                    && effective == chat_template_path
                {
                    return Err(failure);
                }
                if !load_warned {
                    load_warned = true;
                    warn!("Tokenizer fetch for model '{model_id}': {failure}");
                }
                keep_first(failure);
            }
        };
    }

    if let Some((tok, mm, reason)) = deferred {
        warn_deferred_fallback(
            model_id,
            &reason,
            first_failure.as_deref(),
            deadline_untried,
        );
        register_mm_config(app_context, tokenizer_id, model_id, mm);
        return Ok(tok);
    }

    let worker_count = bundles.tried_engines.len();
    let first_failure = first_failure.unwrap_or_default();
    Err(format!(
        "Failed to fetch tokenizer for model '{model_id}' from {worker_count} ready or pending gRPC worker(s), first failure: {first_failure}"
    ))
}

async fn fetch_bundle(worker: &dyn Worker) -> Result<StreamBundle, (String, bool)> {
    let mut policy_refusal = false;
    fetch_bundle_inner(worker, &mut policy_refusal)
        .await
        .map_err(|e| (e, policy_refusal))
}

async fn fetch_bundle_inner(
    worker: &dyn Worker,
    policy_refusal: &mut bool,
) -> Result<StreamBundle, String> {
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
            *policy_refusal = matches!(
                &e,
                WorkerError::ConnectionFailed { reason, .. } if reason == STALE_POOL_TLS_POLICY
            );
            return Err(format!(
                "failed to create gRPC client for worker {} (runtime: {runtime}): {e}",
                worker.redacted_url(),
            ));
        }
    };

    let bundle = backend_client.get_tokenizer().await.map_err(|e| {
        let status = e.downcast_ref::<tonic::Status>();
        *policy_refusal = status.and_then(channel::policy_refusal).is_some();
        let is_unimplemented = status.is_some_and(|s| s.code() == tonic::Code::Unimplemented);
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

/// Unpack and parse on the blocking pool, as for local sources.
async fn install_bundle(
    app_context: &AppContext,
    bundle: Arc<StreamBundle>,
    chat_template_path: Option<&str>,
) -> BundleLoad {
    let chat_template_path = chat_template_path.map(str::to_owned);
    let trust_remote_code = app_context.router_config.trust_remote_code;
    on_the_pool(move || {
        load_tokenizer_from_bundle(&bundle, chat_template_path.as_deref(), trust_remote_code)
    })
    .await
}

/// Register any multimodal configuration under the tokenizer ID.
fn register_mm_config(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    mm_config: Option<MultimodalModelConfig>,
) {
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
        .with_timeout(LOAD_STEP_TIMEOUT) // 5 min for HuggingFace downloads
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
