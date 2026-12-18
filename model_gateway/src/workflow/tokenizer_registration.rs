//! Startup, worker registration and API requests should use this workflow so validation,
//! deduplication and caching agree.

use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, LazyLock,
    },
    task::Poll,
    time::Duration,
};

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
    identity::basic::{ConnectionMode, Worker},
    worker::WorkerStatus,
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    time::Instant,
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

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }
}

/// Per-attempt timeout for the tokenizer registration step (5 min for HuggingFace downloads).
const TOKENIZER_STEP_TIMEOUT: Duration = Duration::from_secs(300);

/// Extra headroom beyond [`smg_grpc_client::GET_TOKENIZER_TIMEOUT`] so a single slow healthy
/// worker keeps its full RPC window plus time to unpack and parse the bundle.
const WORKER_INSTALL_MARGIN: Duration = Duration::from_secs(30);

/// Upper bound on the gRPC worker `GetTokenizer` fetch-and-install phase so stalled worker
/// RPCs or bundle installs cannot exhaust [`TOKENIZER_STEP_TIMEOUT`].
const WORKER_FETCH_BUDGET: Duration = Duration::from_secs(
    smg_grpc_client::GET_TOKENIZER_TIMEOUT.as_secs() + WORKER_INSTALL_MARGIN.as_secs(),
);

/// Maximum wait before hedging the next candidate worker, so a stalled primary leaves the next
/// replica a full RPC window within [`WORKER_FETCH_BUDGET`].
const MAX_HEDGE_DELAY: Duration = Duration::from_secs(15);

/// Cap on concurrent in-flight worker fetches and blocking bundle installs to bound partial
/// stream memory and blocking-pool work across large fleets.
const MAX_IN_FLIGHT_WORKER_FETCHES: usize = 3;

const _: () = assert!(WORKER_FETCH_BUDGET.as_secs() < TOKENIZER_STEP_TIMEOUT.as_secs());
const _: () = assert!(
    MAX_HEDGE_DELAY.as_secs() + smg_grpc_client::GET_TOKENIZER_TIMEOUT.as_secs()
        <= WORKER_FETCH_BUDGET.as_secs()
);
const _: () = assert!(MAX_IN_FLIGHT_WORKER_FETCHES >= 2);

static BUNDLE_INSTALL_PERMITS: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MAX_IN_FLIGHT_WORKER_FETCHES)));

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

type LoadedBundle = (Arc<dyn Tokenizer>, Option<MultimodalModelConfig>);
type InFlightFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
type FetchResult = (usize, Arc<dyn Worker>, Result<StreamBundle, String>);
type ParseResult = (usize, Arc<dyn Worker>, Result<LoadedBundle, String>);

enum AttemptEvent {
    Installed(Box<ParseResult>),
    Permit(Option<OwnedSemaphorePermit>),
    Fetched(FetchResult),
}

fn next_turn(now: Instant, deadline: Instant, remaining_workers: usize) -> Duration {
    let remaining = deadline.saturating_duration_since(now);
    let divisor = u32::try_from(remaining_workers.max(1)).unwrap_or(u32::MAX);
    (remaining / divisor).min(MAX_HEDGE_DELAY)
}

async fn next_completed<T>(in_flight: &mut Vec<InFlightFuture<'_, T>>) -> Option<T> {
    std::future::poll_fn(|cx| {
        for i in 0..in_flight.len() {
            if let Poll::Ready(val) = in_flight[i].as_mut().poll(cx) {
                drop(in_flight.remove(i));
                return Poll::Ready(Some(val));
            }
        }
        if in_flight.is_empty() {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    })
    .await
}

async fn fetch_tokenizer_from_worker(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn Tokenizer>, String> {
    fetch_tokenizer_from_worker_with(
        app_context,
        tokenizer_id,
        model_id,
        WORKER_FETCH_BUDGET,
        Arc::clone(&BUNDLE_INSTALL_PERMITS),
        |worker| async move { fetch_bundle(worker.as_ref()).await },
        |bundle, permit| parse_bundle(app_context, bundle, chat_template_path, permit),
    )
    .await
}

async fn fetch_tokenizer_from_worker_with<F, Fut, P, ParseFut>(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    total_budget: Duration,
    install_permits: Arc<Semaphore>,
    mut fetch: F,
    parse: P,
) -> Result<Arc<dyn Tokenizer>, String>
where
    F: FnMut(Arc<dyn Worker>) -> Fut,
    Fut: Future<Output = Result<StreamBundle, String>> + Send,
    P: Fn(StreamBundle, OwnedSemaphorePermit) -> ParseFut + Sync,
    ParseFut: Future<Output = Result<LoadedBundle, String>> + Send,
{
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
    let deadline = Instant::now() + total_budget;
    let mut fetches: Vec<InFlightFuture<'_, FetchResult>> =
        Vec::with_capacity(MAX_IN_FLIGHT_WORKER_FETCHES);
    let mut installs: Vec<InFlightFuture<'_, ParseResult>> =
        Vec::with_capacity(MAX_IN_FLIGHT_WORKER_FETCHES);
    let mut queued_bundle: Option<(usize, Arc<dyn Worker>, StreamBundle)> = None;
    let mut next_idx = 0usize;
    let mut latest_launched: Option<usize> = None;
    let mut next_hedge_at: Option<Instant> = None;

    loop {
        let active_attempts = fetches.len() + installs.len();
        let hedge_due = next_hedge_at.is_none_or(|h| Instant::now() >= h);
        if queued_bundle.is_none()
            && next_idx < worker_count
            && active_attempts < MAX_IN_FLIGHT_WORKER_FETCHES
            && (active_attempts == 0 || hedge_due)
        {
            let now = Instant::now();
            if now >= deadline {
                let failure = format!(
                    "worker tokenizer fetch for model '{model_id}' exhausted budget ({total_budget:?}) before querying {} remaining worker(s)",
                    worker_count - next_idx,
                );
                warn!("{failure}");
                keep_first(failure);
                break;
            }

            let idx = next_idx;
            next_idx += 1;
            let worker = Arc::clone(&workers[idx]);
            let runtime = worker.metadata().spec.runtime_type;
            info!(
                "Fetching tokenizer from worker: {} (runtime: {})",
                worker.redacted_url(),
                runtime
            );
            let fut = fetch(Arc::clone(&worker));
            fetches.push(Box::pin(async move { (idx, worker, fut.await) }));
            latest_launched = Some(idx);

            next_hedge_at = (next_idx < worker_count)
                .then(|| now + next_turn(now, deadline, worker_count - idx));
        }

        let waiting_permit = queued_bundle.is_some();
        let active_attempts = fetches.len() + installs.len() + usize::from(waiting_permit);
        if active_attempts == 0 {
            break;
        }

        // Suppress hedging and further fetch polling while a bundle waits on a local permit.
        let wait_until = match next_hedge_at {
            Some(hedge) if !waiting_permit && active_attempts < MAX_IN_FLIGHT_WORKER_FETCHES => {
                hedge.min(deadline)
            }
            _ => deadline,
        };
        let outcome = tokio::time::timeout_at(wait_until, async {
            tokio::select! {
                biased;
                Some(done) = next_completed(&mut installs), if !installs.is_empty() => {
                    AttemptEvent::Installed(Box::new(done))
                }
                permit = Arc::clone(&install_permits).acquire_owned(), if waiting_permit => {
                    AttemptEvent::Permit(permit.ok())
                }
                Some(done) = next_completed(&mut fetches), if !waiting_permit && !fetches.is_empty() => {
                    AttemptEvent::Fetched(done)
                }
            }
        })
        .await;

        match outcome {
            Ok(AttemptEvent::Installed(done)) => match *done {
                (_idx, _worker, Ok((tokenizer, mm_config))) => {
                    publish_multimodal_config(app_context, tokenizer_id, model_id, mm_config);
                    return Ok(tokenizer);
                }
                (idx, worker, Err(e)) => {
                    let runtime = worker.metadata().spec.runtime_type;
                    let failure =
                        format!("worker {} (runtime: {runtime}) {e}", worker.redacted_url());
                    if !load_warned {
                        load_warned = true;
                        warn!("Tokenizer fetch for model '{model_id}': {failure}");
                    }
                    keep_first(failure);
                    if latest_launched == Some(idx) && next_idx < worker_count {
                        next_hedge_at = None;
                    }
                }
            },
            Ok(AttemptEvent::Permit(Some(permit))) => {
                if let Some((idx, worker, bundle)) = queued_bundle.take() {
                    let parse_ref = &parse;
                    installs.push(Box::pin(async move {
                        (idx, worker, parse_ref(bundle, permit).await)
                    }));
                    if next_idx < worker_count {
                        let now = Instant::now();
                        next_hedge_at =
                            Some(now + next_turn(now, deadline, worker_count - next_idx + 1));
                    }
                }
            }
            Ok(AttemptEvent::Permit(None)) => {
                let idx = queued_bundle.take().map(|(idx, _, _)| idx);
                keep_first("bundle installation semaphore closed".to_string());
                if idx.is_some() && latest_launched == idx && next_idx < worker_count {
                    next_hedge_at = None;
                }
            }
            Ok(AttemptEvent::Fetched((idx, worker, Ok(bundle)))) => {
                match Arc::clone(&install_permits).try_acquire_owned() {
                    Ok(permit) => {
                        let parse_ref = &parse;
                        installs.push(Box::pin(async move {
                            (idx, worker, parse_ref(bundle, permit).await)
                        }));
                    }
                    Err(_) => queued_bundle = Some((idx, worker, bundle)),
                }
            }
            Ok(AttemptEvent::Fetched((idx, _worker, Err(failure)))) => {
                keep_first(failure);
                if latest_launched == Some(idx) && next_idx < worker_count {
                    next_hedge_at = None;
                }
            }
            Err(_) => {
                if !waiting_permit
                    && active_attempts < MAX_IN_FLIGHT_WORKER_FETCHES
                    && next_idx < worker_count
                    && next_hedge_at.is_some()
                    && Instant::now() < deadline
                {
                    if let Some(prev) = latest_launched {
                        let worker = &workers[prev];
                        let runtime = worker.metadata().spec.runtime_type;
                        warn!(
                            "Worker {} (runtime: {}) get_tokenizer still pending after turn share for model '{model_id}'; hedging next worker",
                            worker.redacted_url(),
                            runtime,
                        );
                    }
                    next_hedge_at = None;
                } else {
                    let failure = format!(
                        "worker tokenizer fetch for model '{model_id}' exceeded budget ({total_budget:?}) with {active_attempts} in-flight worker(s)",
                    );
                    warn!("{failure}");
                    keep_first(failure);
                    break;
                }
            }
        }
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

/// Unpack and parse on the blocking pool while holding `permit` until the blocking work
/// exits, without publishing multimodal configuration until this attempt wins.
async fn parse_bundle(
    app_context: &AppContext,
    bundle: StreamBundle,
    chat_template_path: Option<&str>,
    permit: OwnedSemaphorePermit,
) -> Result<LoadedBundle, String> {
    let chat_template_path = chat_template_path.map(str::to_owned);
    let trust_remote_code = app_context.router_config.trust_remote_code;
    run_with_permit(permit, move || {
        load_tokenizer_from_bundle(&bundle, chat_template_path.as_deref(), trust_remote_code)
    })
    .await
}

fn publish_multimodal_config(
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

#[cfg(test)]
async fn install_bundle(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    bundle: StreamBundle,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let permit = Arc::clone(&BUNDLE_INSTALL_PERMITS)
        .acquire_owned()
        .await
        .map_err(|_| "bundle installation semaphore closed".to_string())?;
    let (tokenizer, mm_config) =
        parse_bundle(app_context, bundle, chat_template_path, permit).await?;
    publish_multimodal_config(app_context, tokenizer_id, model_id, mm_config);
    Ok(tokenizer)
}

struct CancelBlockingOnDrop {
    abort: tokio::task::AbortHandle,
    cancelled: Arc<AtomicBool>,
}

impl Drop for CancelBlockingOnDrop {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.abort.abort();
    }
}

/// Hold `permit` inside the blocking closure until it finishes, so a timed-out or dropped
/// future cannot accumulate unbounded blocking extractions across retries.
async fn run_with_permit<T, F>(permit: OwnedSemaphorePermit, work: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    on_the_pool(move || {
        let _permit = permit;
        work()
    })
    .await
    .unwrap_or_else(|| Err("bundle installation cancelled".to_string()))
}

/// Run `work` on the blocking pool, cancelling queued work if the caller drops before it
/// starts, and propagate panics so the engine ends the attempt without retrying.
async fn on_the_pool<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_in_task = Arc::clone(&cancelled);
    let handle = tokio::task::spawn_blocking(move || {
        if cancelled_in_task.load(Ordering::Acquire) {
            return None;
        }
        Some(work())
    });
    let _cancel_guard = CancelBlockingOnDrop {
        abort: handle.abort_handle(),
        cancelled,
    };
    handle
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
        .with_timeout(TOKENIZER_STEP_TIMEOUT)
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
