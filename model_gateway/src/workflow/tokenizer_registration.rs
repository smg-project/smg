//! Startup, worker registration and API requests should use this workflow so validation,
//! deduplication and caching agree.

use std::{collections::HashSet, ops::ControlFlow, sync::Arc, time::Duration};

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
    registry::Generation,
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
    workflow::steps::local::{
        submit_tokenizer_job::{tokenizer_source, worker_chat_template},
        ReleaseTokenizerStep,
    },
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

struct LoadGateCleanup<'a> {
    locks: &'a DashMap<String, Arc<tokio::sync::Mutex<()>>>,
    key: String,
}

impl Drop for LoadGateCleanup<'_> {
    fn drop(&mut self) {
        self.locks
            .remove_if(&self.key, |_, lock| Arc::strong_count(lock) == 1);
    }
}

struct LoadGateGuard<'a> {
    // Dropped first so the mutex releases before cleanup checks `Arc::strong_count`.
    _permit: tokio::sync::OwnedMutexGuard<()>,
    _cleanup: LoadGateCleanup<'a>,
}

/// A model is pending while any accepted load is in flight, regardless of earlier failures.
/// With autoload enabled, requests for a served model missing its tokenizer get a retry hint
/// unless a [`TokenizerLoadFailure`] is recorded.
#[derive(Debug, Default)]
pub struct TokenizerLoadFailures {
    by_model: DashMap<String, ModelLoadState>,
    load_gates: DashMap<String, Arc<tokio::sync::Mutex<()>>>,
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

    async fn lock_name(&self, name: &str) -> LoadGateGuard<'_> {
        let cleanup = LoadGateCleanup {
            locks: &self.load_gates,
            key: name.to_string(),
        };
        let lock = self
            .load_gates
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let permit = lock.lock_owned().await;
        LoadGateGuard {
            _permit: permit,
            _cleanup: cleanup,
        }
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

        let name = config.name.clone();
        let for_worker = config.for_worker;
        // Serialize loads per name across post-publish validation and rollback so a duplicate
        // cannot observe `AlreadyExists` for a provisional tokenizer.
        let _name_gate = app_context.tokenizer_load_failures.lock_name(&name).await;

        if for_worker {
            return execute_worker_load(&app_context, context).await;
        }

        let config = &context.data.config;
        let id = config.id.clone();
        let source = config.source.clone();
        let chat_template = config.chat_template_path.clone();
        let cache_config = config.cache_config.clone();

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
                    let (tokenizer, _, mm_config) = load_tokenizer(
                        &app_context,
                        &name,
                        &source,
                        chat_template.as_deref(),
                        cache_cfg,
                    )
                    .await?;
                    #[cfg(test)]
                    tests::run_step_hook("after_load", &source).await;
                    cache_multimodal_config(mm_config, &app_context, &id, &name);
                    Ok(tokenizer)
                }
            })
            .await;

        match result {
            Ok(outcome) => {
                let vocab_size = note_load_outcome(&app_context, config, &outcome)?;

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

const MAX_WORKER_REVALIDATION_ROUNDS: usize = 8;
const MAX_SNAPSHOT_RETRIES: usize = 64;

type WorkerCandidate = (String, Option<String>);
type LoadedTokenizer = (
    Arc<dyn Tokenizer>,
    Option<Arc<dyn Worker>>,
    Option<MultimodalModelConfig>,
);

fn step_failed(message: impl Into<String>) -> WorkflowError {
    WorkflowError::StepFailed {
        step_id: StepId::new("load_tokenizer"),
        message: message.into(),
    }
}

#[derive(Default)]
struct LiveModelCandidates {
    candidates: Vec<WorkerCandidate>,
    live_workers: Vec<Arc<dyn Worker>>,
}

impl LiveModelCandidates {
    fn is_backed(&self, cand: &WorkerCandidate, supplier: Option<&Arc<dyn Worker>>) -> bool {
        self.candidates.contains(cand)
            && supplier.is_none_or(|s| self.live_workers.iter().any(|w| Arc::ptr_eq(w, s)))
    }
}

/// `Ok` while a live canonical worker names `cand` and `supplier`, if any, is still registered.
/// Otherwise records the snapshot in `stale` and returns an empty error that only aborts the
/// loader.
async fn ensure_worker_backed(
    ctx: &AppContext,
    model_id: &str,
    cand: &WorkerCandidate,
    supplier: Option<&Arc<dyn Worker>>,
    stale: &parking_lot::Mutex<Option<LiveModelCandidates>>,
) -> Result<(), String> {
    let live = snapshot_live_candidates(ctx, model_id)
        .await
        .map_err(|e| e.to_string())?;
    if live.is_backed(cand, supplier) {
        return Ok(());
    }
    *stale.lock() = Some(live);
    Err(String::new())
}

struct PublishedGuard<'a> {
    ctx: &'a AppContext,
    name: &'a str,
    id: Option<String>,
    next_id: &'a mut String,
}

impl PublishedGuard<'_> {
    fn rollback(&mut self) -> bool {
        let Some(id) = self.id.take() else {
            return false;
        };
        let removed = self
            .ctx
            .tokenizer_registry
            .remove_if_id(self.name, &id)
            .is_some();
        if removed {
            self.ctx.multimodal_config_registry.remove(&id);
            self.ctx.worker_loaded_tokenizers.remove(&id);
        }
        *self.next_id = TokenizerRegistry::generate_id();
        removed
    }
}

impl Drop for PublishedGuard<'_> {
    fn drop(&mut self) {
        self.rollback();
    }
}

fn finish_stale(
    model: &str,
    old_source: &str,
    live: LiveModelCandidates,
    allow_retry: bool,
) -> WorkflowResult<ControlFlow<(), WorkerCandidate>> {
    if let Some(next) = live.candidates.into_iter().next() {
        if !allow_retry {
            debug!(model = %model, old_source = %old_source, "Worker tokenizer entry left the registry before its rollback; not republishing");
            return Ok(ControlFlow::Break(()));
        }
        debug!(model = %model, old_source = %old_source, new_source = %next.0, "Worker tokenizer backing changed mid-load; re-resolving");
        Ok(ControlFlow::Continue(next))
    } else if !live.live_workers.is_empty() {
        Err(step_failed(format!(
            "No live worker for model '{model}' supplies a tokenizer source"
        )))
    } else {
        debug!(model = %model, "Skipping worker tokenizer publication: no live worker serves the model");
        Ok(ControlFlow::Break(()))
    }
}

async fn execute_worker_load(
    app_context: &Arc<AppContext>,
    context: &mut WorkflowContext<TokenizerWorkflowData>,
) -> WorkflowResult<StepResult> {
    let cfg = &context.data.config;
    let (name, cache_config) = (cfg.name.clone(), cfg.cache_config.clone());
    let mut cand = (cfg.source.clone(), cfg.chat_template_path.clone());

    for _ in 0..MAX_WORKER_REVALIDATION_ROUNDS {
        if !app_context.tokenizer_registry.contains(&name) {
            let live = snapshot_live_candidates(app_context, &name).await?;
            if !live.candidates.contains(&cand) {
                if let Some(next) = live.candidates.into_iter().next() {
                    cand = next;
                }
            }
        }
        #[cfg(test)]
        tests::run_step_hook("before_lock", &cand.0).await;

        let id = context.data.config.id.clone();
        let stale = Arc::new(parking_lot::Mutex::new(None::<LiveModelCandidates>));
        let supplier_slot = Arc::new(parking_lot::Mutex::new(None::<Arc<dyn Worker>>));
        let result = app_context
            .tokenizer_registry
            .load(&id, &name, &cand.0, || {
                let (cand, cache_cfg, ctx) =
                    (cand.clone(), cache_config.clone(), Arc::clone(app_context));
                let (name, id) = (name.clone(), id.clone());
                let (stale, supplier_slot) = (Arc::clone(&stale), Arc::clone(&supplier_slot));
                async move {
                    ensure_worker_backed(&ctx, &name, &cand, None, &stale).await?;
                    let res =
                        load_tokenizer(&ctx, &name, &cand.0, cand.1.as_deref(), cache_cfg).await;
                    #[cfg(test)]
                    tests::run_after_load_hook(&res, &cand.0).await;
                    let (tokenizer, supplier, mm_config) = match res {
                        Ok(loaded) => loaded,
                        Err(err) => {
                            ensure_worker_backed(&ctx, &name, &cand, None, &stale).await?;
                            return Err(err);
                        }
                    };
                    ensure_worker_backed(&ctx, &name, &cand, supplier.as_ref(), &stale).await?;
                    *supplier_slot.lock() = supplier;
                    cache_multimodal_config(mm_config, &ctx, &id, &name);
                    // Record ownership under the per-name lock before publication so readers
                    // can identify worker-loaded entries as soon as they appear.
                    ctx.worker_loaded_tokenizers.insert(id);
                    Ok(tokenizer)
                }
            })
            .await;

        let (live, allow_retry) = match result {
            Ok(outcome) => {
                let mut rolled_back = None;
                if let LoadOutcome::Loaded { id: ref lid } = outcome {
                    let mut guard = PublishedGuard {
                        ctx: app_context,
                        name: &name,
                        id: Some(lid.clone()),
                        next_id: &mut context.data.config.id,
                    };
                    let supplier = supplier_slot.lock().take();
                    let live = snapshot_live_candidates(app_context, &name).await?;
                    if live.is_backed(&cand, supplier.as_ref()) {
                        guard.id = None;
                    } else {
                        #[cfg(test)]
                        tests::run_step_hook("before_rollback_remove", &cand.0).await;
                        let removed = guard.rollback();
                        drop(guard);
                        let live = if removed || !app_context.tokenizer_registry.contains(&name) {
                            let live = snapshot_live_candidates(app_context, &name).await?;
                            (removed || !app_context.tokenizer_registry.contains(&name))
                                .then_some(live)
                        } else {
                            None
                        };
                        let Some(live) = live else {
                            debug!(model = %name, old_source = %cand.0, "Worker tokenizer entry left the registry before its rollback; not republishing");
                            return Ok(StepResult::Success);
                        };
                        rolled_back = Some((live, removed));
                    }
                }
                let Some(stale_outcome) = rolled_back else {
                    let vocab_size =
                        note_load_outcome(app_context, &context.data.config, &outcome)?;
                    if matches!(outcome, LoadOutcome::Loaded { .. }) {
                        ReleaseTokenizerStep::release_if_unserved(app_context, &name);
                    }
                    if let Some(size) = vocab_size {
                        context.data.vocab_size = Some(size);
                    }
                    return Ok(StepResult::Success);
                };
                stale_outcome
            }
            Err(e) => match stale.lock().take() {
                Some(live) => (live, true),
                None => {
                    error!("Failed to load tokenizer '{}': {}", name, e);
                    return Err(step_failed(e.to_string()));
                }
            },
        };
        match finish_stale(&name, &cand.0, live, allow_retry)? {
            ControlFlow::Break(()) => return Ok(StepResult::Success),
            ControlFlow::Continue(next) => cand = next,
        }
    }

    warn!(model = %name, rounds = MAX_WORKER_REVALIDATION_ROUNDS, "Worker tokenizer source kept changing across revalidation rounds");
    Err(step_failed(format!(
        "Tokenizer source for model '{name}' changed across {MAX_WORKER_REVALIDATION_ROUNDS} revalidation rounds"
    )))
}

async fn snapshot_live_candidates(
    ctx: &AppContext,
    model_id: &str,
) -> WorkflowResult<LiveModelCandidates> {
    for _ in 0..MAX_SNAPSHOT_RETRIES {
        let Some(generation) = ctx.worker_registry.canonical_model_generation(model_id) else {
            return Ok(LiveModelCandidates::default());
        };
        if generation.members().is_empty() {
            return Ok(LiveModelCandidates::default());
        }
        let mut tiers: [Vec<(Arc<dyn Worker>, bool)>; 3] = Default::default();
        for worker in generation.members().iter() {
            if !worker.connection_mode().uses_grpc_pipeline() {
                continue;
            }
            #[cfg(test)]
            tests::run_step_hook("before_current_worker", worker.url()).await;
            let Some((status, imported)) = ctx.worker_registry.with_current_worker(worker, || {
                let imported = ctx
                    .worker_registry
                    .get_id_by_url(worker.url())
                    .is_some_and(|id| registered_by_no_workflow(ctx, &id));
                (worker.status(), imported)
            }) else {
                continue;
            };
            let tier = match status {
                WorkerStatus::Ready => 0,
                WorkerStatus::Pending => 1,
                WorkerStatus::NotReady | WorkerStatus::Failed => 2,
                WorkerStatus::Draining => continue,
            };
            tiers[tier].push((Arc::clone(worker), imported));
        }
        let cfg = &ctx.router_config;
        let (mut candidates, mut live_workers) = (Vec::new(), Vec::new());
        for (worker, imported) in tiers.into_iter().flatten() {
            if let Some(src) = tokenizer_source(
                &worker.metadata().spec.labels,
                cfg.tokenizer_path.as_deref(),
                cfg.model_path.as_deref(),
            ) {
                let tpl = worker_chat_template(ctx, model_id, worker.as_ref(), imported).await;
                #[cfg(test)]
                tests::run_step_hook("after_template", worker.url()).await;
                let cand = (src.to_owned(), tpl);
                if !candidates.contains(&cand) {
                    candidates.push(cand);
                }
            }
            live_workers.push(worker);
        }
        if ctx
            .worker_registry
            .canonical_model_generation(model_id)
            .is_some_and(|now| Arc::ptr_eq(&generation, &now))
        {
            return Ok(LiveModelCandidates {
                candidates,
                live_workers,
            });
        }
    }
    Err(step_failed(format!(
        "Worker membership for model '{model_id}' kept changing while snapshotting tokenizer candidates"
    )))
}

/// Try a local path or Hugging Face first, then a gRPC worker bundle on failure.
/// With remote code enabled, a `ChatTemplateLoadError` skips the fallback even for
/// an untrusted registration source.
async fn load_tokenizer(
    app_context: &AppContext,
    model_id: &str,
    source: &str,
    chat_template: Option<&str>,
    cache_cfg: Option<TokenizerCacheConfig>,
) -> Result<LoadedTokenizer, String> {
    let config = &app_context.router_config;
    // Only the source selected at startup may execute checkpoint code.
    let trust_remote_code = config.trust_remote_code.then(|| {
        config
            .tokenizer_path
            .as_deref()
            .or(config.model_path.as_deref())
            == Some(source)
    });
    let loaded = match load_from_source(source, chat_template, trust_remote_code).await {
        Ok(tok) => (tok, None, None),
        Err(error) if trust_remote_code.is_some() && error.is::<ChatTemplateLoadError>() => {
            return Err(error.to_string())
        }
        Err(local_err) => {
            debug!(
                    "Local tokenizer load failed for source '{}', attempting to fetch from worker. Error: {:?}",
                    source, local_err
                );

            fetch_tokenizer_from_worker(app_context, model_id, chat_template)
                    .await
                    .map_err(|worker_err| {
                        format!(
                            "Failed to load tokenizer locally ({local_err}) and remotely from worker ({worker_err})"
                        )
                    })?
        }
    };

    Ok((with_optional_cache(loaded.0, cache_cfg), loaded.1, loaded.2))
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
    model_id: &str,
    chat_template_path: Option<&str>,
) -> Result<LoadedTokenizer, String> {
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

        match install_bundle(app_context, bundle, chat_template_path).await {
            Ok((tokenizer, mm_config)) => return Ok((tokenizer, Some(worker), mm_config)),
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

/// Unpack and parse on the blocking pool, as for local sources.
async fn install_bundle(
    app_context: &AppContext,
    bundle: StreamBundle,
    chat_template_path: Option<&str>,
) -> Result<(Arc<dyn Tokenizer>, Option<MultimodalModelConfig>), String> {
    let chat_template_path = chat_template_path.map(str::to_owned);
    let trust_remote_code = app_context.router_config.trust_remote_code;
    let (tokenizer, mm_config) = on_the_pool(move || {
        load_tokenizer_from_bundle(&bundle, chat_template_path.as_deref(), trust_remote_code)
    })
    .await?;
    Ok((tokenizer, mm_config))
}

fn cache_multimodal_config(
    mm_config: Option<MultimodalModelConfig>,
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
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
