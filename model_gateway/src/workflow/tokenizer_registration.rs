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
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
    worker::{EngineDial, WorkerStatus},
};
use tokio::sync::broadcast::error::RecvError;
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
                MultimodalModelConfig,
            },
        },
    },
    workflow::steps::local::{submit_tokenizer_job::tokenizer_source, ReleaseTokenizerStep},
};

const TOKENIZER_LOAD_TIMEOUT: Duration = Duration::from_secs(300);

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

const REMOVED_SKIP_MSG: &str = "Tokenizer was removed; skipping worker autoload";

#[derive(Debug, Default)]
struct ModelLoadState {
    in_flight: u32,
    failure: Option<TokenizerLoadFailure>,
    recheck_on_end: Option<Option<WorkerId>>,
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
        self.start_load(model, false);
    }

    pub(crate) fn start_load(&self, model: &str, keep_removed: bool) {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        if state.in_flight == 0 {
            state.recheck_on_end = None;
        }
        state.in_flight += 1;
        if !keep_removed || state.failure != Some(TokenizerLoadFailure::Removed) {
            state.failure = None;
        }
    }

    /// Returns `true` when no loads remain for this model, including when [`Self::load_started`]
    /// was never called. In that case this creates no state.
    pub fn load_ended(&self, model: &str) -> bool {
        let Some(mut state) = self.by_model.get_mut(model) else {
            return true;
        };
        state.in_flight = state.in_flight.saturating_sub(1);
        let last = state.in_flight == 0;
        if last {
            state.recheck_on_end = None;
        }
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

    pub(crate) fn clear_unserved(&self, workers: &WorkerRegistry) {
        self.by_model
            .retain(|model, state| state.in_flight > 0 || workers.model_has_workers(model));
    }

    pub(crate) fn mark_removed(&self, model: &str) -> bool {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        state.recheck_on_end = None;
        state.failure.replace(TokenizerLoadFailure::Removed) != Some(TokenizerLoadFailure::Removed)
    }

    pub(crate) fn is_removed(&self, model: &str) -> bool {
        self.by_model
            .get(model)
            .is_some_and(|state| state.failure == Some(TokenizerLoadFailure::Removed))
    }

    pub(crate) fn begin_reconcile(
        &self,
        model: &str,
        allow_initial: bool,
        arm_recheck: bool,
        preferred: Option<&WorkerId>,
        has_source: bool,
    ) -> bool {
        let Some(mut state) = self.by_model.get_mut(model) else {
            return allow_initial;
        };
        if state.in_flight > 0 {
            if arm_recheck && state.failure != Some(TokenizerLoadFailure::Removed) {
                let prev = state.recheck_on_end.take().flatten();
                state.recheck_on_end = Some(preferred.cloned().or(prev));
            }
            return false;
        }
        match state.failure {
            Some(TokenizerLoadFailure::Removed) => false,
            Some(TokenizerLoadFailure::Failed(_)) => true,
            Some(TokenizerLoadFailure::NoSource) => has_source,
            None => allow_initial,
        }
    }

    #[must_use]
    pub(crate) fn finish_load(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        result: &Result<String, String>,
    ) -> Option<Option<WorkerId>> {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        state.in_flight = state.in_flight.saturating_sub(1);
        if state.in_flight > 0 {
            return None;
        }
        let recheck = state.recheck_on_end.take();
        let (loaded, served) = (registry.contains(model), workers.model_has_workers(model));
        if !loaded && served && state.failure == Some(TokenizerLoadFailure::Removed) {
            return None;
        }
        let newly_failed = match result {
            Err(error) if !loaded && served => {
                let prev = state
                    .failure
                    .replace(TokenizerLoadFailure::Failed(error.clone()));
                prev != state.failure
            }
            _ => {
                state.failure = None;
                false
            }
        };
        drop(state);
        self.forget_if_blank(model);
        if let (false, Err(error)) = (loaded, result) {
            if !served {
                debug!(name = %model, error = %error, "Tokenizer load failed for a name no served model carries; nothing to record");
            } else if newly_failed {
                warn!(model = %model, error = %error, "Tokenizer load failed for a served model; its requests answer 503 tokenizer_load_failed until a tokenizer is registered");
            }
        }
        (!loaded && served).then_some(recheck).flatten()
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
            state.in_flight == 0 && state.failure.is_none() && state.recheck_on_end.is_none()
        });
    }
}

/// Call when a worker, operator or startup registration job ends. Success clears the failure.
/// Record a failure only for the last load in flight of a served model without a tokenizer.
/// A failed duplicate leaves the existing registration intact.
/// Discards any armed recheck; internal callers use `TokenizerLoadFailures::finish_load`.
pub fn note_tokenizer_load_outcome(
    failures: &TokenizerLoadFailures,
    registry: &TokenizerRegistry,
    workers: &WorkerRegistry,
    model: &str,
    result: &Result<String, String>,
) {
    let _ = failures.finish_load(registry, workers, model, result);
}

/// Record [`TokenizerLoadFailure::Removed`] for a still-served model and disarm pending rechecks.
pub fn note_tokenizer_removed(
    failures: &TokenizerLoadFailures,
    workers: &WorkerRegistry,
    name: &str,
) {
    if workers.model_has_workers(name) && failures.mark_removed(name) {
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
        let deadline = tokio::time::Instant::now() + TOKENIZER_LOAD_TIMEOUT;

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

        let result = if for_worker {
            match load_worker_tokenizer(&app_context, &id, &name, cache_config, deadline).await {
                Ok(Some(outcome)) => Ok(outcome),
                Ok(None) => return Ok(StepResult::Success),
                Err(e) => Err(e),
            }
        } else {
            app_context
                .tokenizer_registry
                .load(&id, &name, &source, || {
                    load_tokenizer(
                        &app_context,
                        &id,
                        &name,
                        &source,
                        chat_template.as_deref(),
                        cache_config,
                    )
                })
                .await
        };

        match result {
            Ok(outcome) => {
                let loaded = for_worker && matches!(outcome, LoadOutcome::Loaded { .. });
                if loaded && app_context.tokenizer_load_failures.is_removed(&name) {
                    let removed = app_context.tokenizer_registry.remove_if_id(&name, &id);
                    if removed.is_some() {
                        app_context.multimodal_config_registry.remove(&id);
                        app_context.worker_loaded_tokenizers.remove(&id);
                    }
                    return Err(WorkflowError::StepFailed {
                        step_id: StepId::new("load_tokenizer"),
                        message: REMOVED_SKIP_MSG.to_string(),
                    });
                }
                let vocab_size = note_load_outcome(&app_context, config, &outcome)?;
                // Recheck after publication. If the last worker left mid-load, its removal
                // could not release the unpublished entry.
                if loaded {
                    ReleaseTokenizerStep::release_if_unserved(&app_context, &name);
                }

                if let Some(size) = vocab_size {
                    context.data.vocab_size = Some(size);
                }

                Ok(StepResult::Success)
            }
            Err(e) => {
                let message = e.to_string();
                if message != REMOVED_SKIP_MSG {
                    error!("Failed to load tokenizer '{}': {}", name, message);
                }
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("load_tokenizer"),
                    message,
                })
            }
        }
    }

    fn is_retryable(&self, error: &WorkflowError) -> bool {
        !matches!(
            error,
            WorkflowError::StepFailed { message, .. } if message == REMOVED_SKIP_MSG
        )
    }
}

fn trust_remote_code_for_source(app_context: &AppContext, source: &str) -> Option<bool> {
    let config = &app_context.router_config;
    // Only the source selected at startup may execute checkpoint code.
    config.trust_remote_code.then(|| {
        config
            .tokenizer_path
            .as_deref()
            .or(config.model_path.as_deref())
            == Some(source)
    })
}

async fn load_worker_tokenizer(
    ctx: &AppContext,
    id: &str,
    name: &str,
    cache_cfg: Option<TokenizerCacheConfig>,
    deadline: tokio::time::Instant,
) -> Result<Option<LoadOutcome>, llm_tokenizer::LoadError> {
    let mut unserved = false;
    let outcome = ctx
        .tokenizer_registry
        .load_with_source(id, name, || async {
            if ctx.tokenizer_load_failures.is_removed(name) {
                return Err(REMOVED_SKIP_MSG.to_string());
            }
            let mut events = ctx.worker_registry.subscribe_events();
            let loaded = if live_grpc_workers(ctx, name).is_empty() {
                unserved = true;
                Err(String::new())
            } else {
                let stop_when_unserved = async {
                    loop {
                        match events.recv().await {
                            Ok(WorkerEvent::Removed { .. } | WorkerEvent::Replaced { .. })
                            | Err(RecvError::Lagged(_))
                                if live_grpc_workers(ctx, name).is_empty() =>
                            {
                                return;
                            }
                            Err(RecvError::Closed) => std::future::pending::<()>().await,
                            _ => {}
                        }
                    }
                };
                tokio::select! {
                    biased;
                    () = stop_when_unserved => { unserved = true; Err(String::new()) }
                    res = load_for_worker(ctx, id, name, deadline) => res,
                }
            };
            if ctx.tokenizer_load_failures.is_removed(name) {
                ctx.multimodal_config_registry.remove(id);
                return Err(REMOVED_SKIP_MSG.to_string());
            }
            match loaded {
                Ok((tok, src)) if !live_grpc_workers(ctx, name).is_empty() => {
                    ctx.worker_loaded_tokenizers.insert(id.to_owned());
                    Ok((with_optional_cache(tok, cache_cfg), src))
                }
                res => {
                    ctx.multimodal_config_registry.remove(id);
                    unserved |= res.is_ok() || live_grpc_workers(ctx, name).is_empty();
                    Err(res.err().unwrap_or_default())
                }
            }
        })
        .await;
    if unserved {
        debug!("Skipped worker tokenizer load for '{name}': no live gRPC workers remain");
        return Ok(None);
    }
    outcome.map(Some)
}

fn live_grpc_workers(ctx: &AppContext, model_id: &str) -> Vec<(Arc<dyn Worker>, bool)> {
    let (reg, follows) = (&ctx.worker_registry, ctx.follows_controller());
    let mut out: Vec<_> = reg
        .get_by_model(model_id)
        .iter()
        .filter_map(|entry| {
            let id = reg.get_id_by_url(entry.url())?;
            let w = reg.get(&id)?;
            let canonical = w.model_id() == model_id || w.any_model(&mut |c| c.id == model_id);
            let imported = follows || reg.origin_of(&id)? == WorkerOrigin::Mesh;
            (canonical && w.connection_mode().uses_grpc_pipeline()).then_some((w, imported))
        })
        .collect();
    out.sort_by_key(|(w, imported)| {
        let rank = match w.status() {
            WorkerStatus::Ready => 0u8,
            WorkerStatus::Pending => 1,
            WorkerStatus::NotReady => 2,
            WorkerStatus::Draining => 3,
            WorkerStatus::Failed => 4,
        };
        (rank, *imported)
    });
    out
}

fn worker_source<'a>(ctx: &'a AppContext, worker: &'a dyn Worker) -> Option<&'a str> {
    let cfg = &ctx.router_config;
    tokenizer_source(
        &worker.metadata().spec.labels,
        cfg.tokenizer_path.as_deref(),
        cfg.model_path.as_deref(),
    )
}

async fn resolve_chat_template(
    ctx: &AppContext,
    worker: &dyn Worker,
    model_id: &str,
    imported: bool,
) -> Option<String> {
    let card = worker
        .models()
        .into_iter()
        .find(|card| card.id == model_id)
        .and_then(|card| card.chat_template);
    match card {
        Some(p) if !imported || tokio::fs::try_exists(&p).await.unwrap_or(false) => Some(p),
        card => ctx.router_config.chat_template.clone().or(card),
    }
}

fn candidate_share(deadline: tokio::time::Instant, slots: usize) -> Option<Duration> {
    let remaining = deadline
        .checked_duration_since(tokio::time::Instant::now())
        .filter(|d| !d.is_zero())?;
    let share = remaining / u32::try_from(slots.max(1)).unwrap_or(u32::MAX);
    Some(if share.is_zero() { remaining } else { share })
}

async fn load_for_worker(
    ctx: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    deadline: tokio::time::Instant,
) -> Result<(Arc<dyn Tokenizer>, String), String> {
    let (mut tried, mut first_err) = (HashSet::new(), None::<String>);
    loop {
        let live = live_grpc_workers(ctx, model_id);
        let has_bundles = live.iter().any(|(w, _)| {
            *w.connection_mode() == ConnectionMode::Grpc
                && matches!(w.status(), WorkerStatus::Ready | WorkerStatus::Pending)
        });
        let (mut seen, mut remaining) = (HashSet::new(), Vec::new());
        for (w, imported) in &live {
            if let Some(src) = worker_source(ctx, w.as_ref()) {
                let key = (
                    src.to_owned(),
                    resolve_chat_template(ctx, w.as_ref(), model_id, *imported).await,
                );
                if !tried.contains(&key) && seen.insert(key.clone()) {
                    remaining.push(key);
                }
            }
        }
        let Some((source, tpl)) = remaining.first().cloned() else {
            break;
        };
        tried.insert((source.clone(), tpl.clone()));

        let Some(share) = candidate_share(deadline, remaining.len() + usize::from(has_bundles))
        else {
            let msg = format!("source '{source}': load budget exhausted");
            debug!("Local tokenizer load failed for model '{model_id}' ({msg})");
            first_err.get_or_insert(msg);
            break;
        };
        let trust = trust_remote_code_for_source(ctx, &source);
        let failure =
            match tokio::time::timeout(share, load_from_source(&source, tpl.as_deref(), trust))
                .await
            {
                Ok(Ok(tok)) => return Ok((tok, source)),
                Ok(Err(e)) if trust.is_some() && e.is::<ChatTemplateLoadError>() => {
                    return Err(e.to_string());
                }
                Ok(Err(e)) => format!("source '{source}': {e}"),
                Err(_) => format!("source '{source}': timed out after {share:?}"),
            };
        debug!("Local tokenizer load failed for model '{model_id}' ({failure})");
        first_err.get_or_insert(failure);
    }

    let (mut seen, mut suppliers) = (HashSet::new(), Vec::new());
    for (w, imported) in live_grpc_workers(ctx, model_id) {
        if *w.connection_mode() != ConnectionMode::Grpc
            || !matches!(w.status(), WorkerStatus::Ready | WorkerStatus::Pending)
        {
            continue;
        }
        let tpl = resolve_chat_template(ctx, w.as_ref(), model_id, imported).await;
        if seen.insert((tokenizer_worker_key(w.as_ref()), tpl.clone())) {
            suppliers.push((w, tpl));
        }
    }
    let local_err = match tried.len() {
        0 => None,
        1 => first_err,
        n => Some(format!(
            "{n} source(s), first failure: {}",
            first_err.unwrap_or_default()
        )),
    };
    match fetch_tokenizer_from_suppliers(ctx, tokenizer_id, model_id, suppliers, Some(deadline))
        .await
    {
        Ok((tok, supplier)) => Ok((
            tok,
            worker_source(ctx, supplier.as_ref())
                .unwrap_or(model_id)
                .to_owned(),
        )),
        Err(worker_err) => Err(match local_err {
            Some(err) => format!(
                "Failed to load tokenizer locally ({err}) and remotely from worker ({worker_err})"
            ),
            None => format!(
                "Failed to load tokenizer for model '{model_id}' from worker ({worker_err})"
            ),
        }),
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
    let trust_remote_code = trust_remote_code_for_source(app_context, source);
    let base_tokenizer = match load_from_source(source, chat_template, trust_remote_code).await {
        Ok(tok) => tok,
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
    tokenizer_id: &str,
    model_id: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let workers = tokenizer_workers(&app_context.worker_registry, model_id)
        .into_iter()
        .map(|worker| (worker, chat_template_path.map(str::to_owned)))
        .collect();
    fetch_tokenizer_from_suppliers(app_context, tokenizer_id, model_id, workers, None)
        .await
        .map(|(tok, _)| tok)
}

async fn fetch_tokenizer_from_suppliers(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    workers: Vec<(Arc<dyn Worker>, Option<String>)>,
    deadline: Option<tokio::time::Instant>,
) -> Result<(Arc<dyn Tokenizer>, Arc<dyn Worker>), String> {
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

    for (idx, (worker, chat_template_path)) in workers.into_iter().enumerate() {
        let runtime = worker.metadata().spec.runtime_type;
        info!(
            "Fetching tokenizer from worker: {} (runtime: {})",
            worker.redacted_url(),
            runtime
        );

        let bundle = match deadline {
            Some(d) => match candidate_share(d, worker_count - idx) {
                Some(s) => tokio::time::timeout(s, fetch_bundle(worker.as_ref()))
                    .await
                    .unwrap_or_else(|_| {
                        Err(format!(
                            "worker {} (runtime: {runtime}) timed out after {s:?}",
                            worker.redacted_url()
                        ))
                    }),
                None => {
                    keep_first(format!(
                        "worker {} (runtime: {runtime}) skipped: load budget exhausted",
                        worker.redacted_url()
                    ));
                    break;
                }
            },
            None => fetch_bundle(worker.as_ref()).await,
        };
        let bundle = match bundle {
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
            chat_template_path.as_deref(),
        )
        .await
        {
            Ok(tokenizer) => return Ok((tokenizer, worker)),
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
        .with_timeout(TOKENIZER_LOAD_TIMEOUT) // 5 min for HuggingFace downloads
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
