use std::{collections::HashMap, sync::Arc};

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use openai_protocol::worker::{
    HealthCheckUpdate, ResilienceUpdate, WorkerErrorResponse, WorkerInfo, WorkerListOrigin,
    WorkerSpec, WorkerStatus, WorkerUpdateRequest,
};
use serde_json::json;
use smg_auth::AuditResource;
use smg_service_discovery::{DISCOVERY_LABEL_PREFIX, DISCOVERY_PROVIDER_LABEL};
use smg_worker::{
    health::manager::MAX_PROBE_DELAY,
    http_dispatch::HttpDrainObservationError,
    identity::{
        basic::{merge_labels, worker_to_info, Worker, WorkerType},
        endpoint::Endpoint,
        metadata::check_worker_key,
    },
    jobs::{queue::QueueJob, WorkerJobAsker},
    labels::{has_control_character, DECLARED_PROVIDER_LABEL, SHADOW_LABEL},
    registry::{WorkerId, WorkerOrigin},
    worker::JobStatus,
    workflow::{find_workers_by_url, RemovalSelection, WorkerRemovalRequest, SETTLE_STEP_TIMEOUT},
};
use tracing::warn;
use uuid::Uuid;

use super::worker_drains::{DrainReceipt, DrainReceiptStore, DrainStatus};
#[cfg(test)]
use crate::workflow::steps::shared::registration_hold;
use crate::{
    config::{
        unused_credentials_warning, validate_worker_url, validation::ConfigValidator,
        CircuitBreakerConfig, RetryConfig, RouterConfig,
    },
    routers::{
        common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder,
        provider_support,
    },
    workflow::{
        engines::AcquisitionWatch,
        job_queue::{add_worker_in_flight, cancel_registration},
        Job, JobQueue, WorkerRegistrationMode,
    },
};

/// Must run before `WorkerRegistry::reserve_id_for_url` so rejected input never leaves an orphaned
/// reservation.
fn validate_worker_url_request(url: &str) -> Result<(), WorkerServiceError> {
    validate_worker_url(url).map_err(|e| WorkerServiceError::BadRequest {
        message: e.to_string(),
    })?;
    if let Some(warning) = unused_credentials_warning(url) {
        warn!("{warning}");
    }
    Ok(())
}

/// Longest URL a registration takes: longer ones are not addresses of a
/// worker but a mistake or a probe, and every log line and metric label
/// derived from the URL would carry them.
const MAX_WORKER_URL_BYTES: usize = 2048;
pub(crate) const MAX_WORKER_LABELS: usize = 128;
const MAX_LABEL_KEY_BYTES: usize = 128;
const MAX_LABEL_VALUE_BYTES: usize = 4096;
/// The routers read these as a positive count; any other value is read as "not reported", silently.
const WINDOW_LABELS: [&str; 2] = ["max_running_requests", "max_num_seqs"];
const COUNT_LABELS: [&str; 1] = ["dp_size"];
/// Spelled `"true"` or `"false"`; any other spelling is read as unset, silently.
const BOOLEAN_LABELS: [&str; 2] = ["supports_vision", "realtime"];

fn bad_request(message: String) -> WorkerServiceError {
    WorkerServiceError::BadRequest { message }
}

/// Applied where the answer is written: the engine load and the manifest export read the registered
/// address.
fn redacted(mut info: WorkerInfo) -> WorkerInfo {
    let url = info.spec.redacted_url();
    let base = info
        .spec
        .dp_base_url
        .as_deref()
        .map(|base| match url.rsplit_once('@') {
            Some((shown, _)) if info.spec.url_is_ranked() => shown.to_string(),
            _ => WorkerSpec::new(base).redacted_url(),
        });
    if let Some(status) = &mut info.job_status {
        if status.worker_url == info.spec.url {
            status.worker_url.clone_from(&url);
        } else {
            status.worker_url = WorkerSpec::new(status.worker_url.as_str()).redacted_url();
        }
    }
    if url != info.spec.url || base != info.spec.dp_base_url {
        let spec = Arc::make_mut(&mut info.spec);
        spec.dp_base_url = base;
        spec.url = url;
    }
    info
}

pub(crate) fn logged_strings(
    card: &openai_protocol::model_card::ModelCard,
) -> [(&'static str, Option<&str>); 3] {
    [
        ("models[].id", Some(card.id.as_str())),
        (
            "models[].reasoning_parser",
            card.reasoning_parser.as_deref(),
        ),
        ("models[].tool_parser", card.tool_parser.as_deref()),
    ]
}

pub(crate) fn control_character_refusal<'a>(
    strings: impl IntoIterator<Item = (&'static str, Option<&'a str>)>,
) -> Option<String> {
    strings
        .into_iter()
        .find(|(_, text)| text.is_some_and(has_control_character))
        .map(|(field, _)| format!("{field} must not contain control characters"))
}

/// The bounds a registration body must satisfy before any job is queued:
/// the URL's length, and no control character in it, in a model's id or in
/// a parser's name; the labels' count, charset and size, the shape of the
/// labels the routers read as numbers or booleans and none under the prefix
/// reserved for discovery; the fields the routers rely on (a positive,
/// finite cost; a KV block size and a data-parallel size of at least 1; a
/// rank only with a size and below it; a bootstrap port that is a port); a
/// probe interval and a probe timeout the health schedule can hold; breaker and
/// retry overrides at the floors of the global settings. A violation is a
/// `400 Bad Request` naming the field.
fn validate_spec(spec: &WorkerSpec, base_retry: &RetryConfig) -> Result<(), WorkerServiceError> {
    if spec.url.len() > MAX_WORKER_URL_BYTES {
        return Err(bad_request(format!(
            "url is {} bytes long; at most {MAX_WORKER_URL_BYTES} are accepted",
            spec.url.len()
        )));
    }
    // Log lines and a failed job's text write these as they came, so a line
    // break in one would start a line of the caller's choosing.
    let of_models = spec.models.iter().flat_map(logged_strings);
    let strings = std::iter::once(("url", Some(spec.url.as_str()))).chain(of_models);
    if let Some(refusal) = control_character_refusal(strings) {
        return Err(bad_request(refusal));
    }
    spec.check_key()
        .map_err(|why| bad_request(why.to_owned()))?;
    validate_labels(&spec.labels)?;
    validate_cost(spec.cost)?;
    validate_health(&spec.health)?;
    validate_resilience(&spec.resilience, base_retry)?;
    if spec.kv_block_size == Some(0) {
        return Err(bad_request(
            "kv_block_size must be at least 1 (tokens per KV block)".to_string(),
        ));
    }
    if spec.bootstrap_port == Some(0) {
        return Err(bad_request(
            "bootstrap_port must be a port from 1 to 65535".to_string(),
        ));
    }
    match (spec.dp_rank, spec.dp_size) {
        (Some(_), None) => Err(bad_request(
            "dp_rank needs dp_size: the rank is a position in a data-parallel group of that size"
                .to_string(),
        )),
        (_, Some(0)) => Err(bad_request("dp_size must be at least 1".to_string())),
        (Some(rank), Some(size)) if rank >= size => Err(bad_request(format!(
            "dp_rank {rank} is not below dp_size {size}"
        ))),
        _ => Ok(()),
    }
}

fn validate_update(update: &WorkerUpdateRequest) -> Result<(), WorkerServiceError> {
    if let Some(cost) = update.cost {
        validate_cost(cost)?;
    }
    if let Some(labels) = &update.labels {
        validate_labels(labels)?;
    }
    if let Some(health) = &update.health {
        validate_health(health)?;
    }
    Ok(())
}

fn validate_cost(cost: f32) -> Result<(), WorkerServiceError> {
    if !cost.is_finite() || cost <= 0.0 {
        return Err(bad_request(format!(
            "cost must be a finite number above 0 (baseline 1.0), not {cost}"
        )));
    }
    Ok(())
}

fn validate_resilience(
    resilience: &ResilienceUpdate,
    base_retry: &RetryConfig,
) -> Result<(), WorkerServiceError> {
    // A given zero is refused whatever the breaker's switches say; an override left out passes.
    ConfigValidator::validate_circuit_breaker(
        [
            "resilience.cb_failure_threshold",
            "resilience.cb_success_threshold",
            "resilience.cb_timeout_secs",
            "resilience.cb_window_secs",
        ],
        &CircuitBreakerConfig {
            failure_threshold: resilience.cb_failure_threshold.unwrap_or(1),
            success_threshold: resilience.cb_success_threshold.unwrap_or(1),
            timeout_duration_secs: resilience.cb_timeout_secs.unwrap_or(1),
            window_duration_secs: resilience.cb_window_secs.unwrap_or(1),
        },
    )
    .map_err(|e| bad_request(e.to_string()))?;
    if resilience.max_retries == Some(0) {
        return Err(bad_request(
            "resilience.max_retries must be at least 1 (set to 1 to disable retries)".to_string(),
        ));
    }
    if resilience.initial_backoff_ms == Some(0) {
        return Err(bad_request(
            "resilience.initial_backoff_ms must be greater than 0".to_string(),
        ));
    }
    if resilience.max_backoff_ms == Some(0) {
        return Err(bad_request(
            "resilience.max_backoff_ms must be greater than 0".to_string(),
        ));
    }
    if resilience.initial_backoff_ms.is_some() || resilience.max_backoff_ms.is_some() {
        let initial = resilience
            .initial_backoff_ms
            .unwrap_or(base_retry.initial_backoff_ms);
        let max = resilience
            .max_backoff_ms
            .unwrap_or(base_retry.max_backoff_ms);
        if max < initial {
            return Err(bad_request(format!(
                "resilience.max_backoff_ms ({max}) must be >= resilience.initial_backoff_ms ({initial})"
            )));
        }
    }
    if let Some(multiplier) = resilience.backoff_multiplier {
        if !multiplier.is_finite() || multiplier < 1.0 {
            return Err(bad_request(format!(
                "resilience.backoff_multiplier must be a finite number >= 1.0, not {multiplier}"
            )));
        }
    }
    if let Some(jitter) = resilience.jitter_factor {
        if !(0.0..=1.0).contains(&jitter) {
            return Err(bad_request(format!(
                "resilience.jitter_factor must be a finite number between 0.0 and 1.0, not {jitter}"
            )));
        }
    }
    Ok(())
}

/// The schedule adds each delay to its clock.
fn validate_health(health: &HealthCheckUpdate) -> Result<(), WorkerServiceError> {
    let max = MAX_PROBE_DELAY.as_secs();
    let delays = [
        ("check_interval_secs", health.check_interval_secs),
        ("timeout_secs", health.timeout_secs),
    ];
    for (field, secs) in delays {
        if let Some(secs) = secs.filter(|secs| *secs > max) {
            return Err(bad_request(format!(
                "health.{field} is {secs}; at most {max} (thirty years) are accepted"
            )));
        }
    }
    Ok(())
}

fn shown_key(key: &str) -> String {
    const SHOWN: usize = 64;
    if key.chars().count() <= SHOWN {
        return format!("{key:?}");
    }
    let head: String = key.chars().take(SHOWN).collect();
    format!("{head:?}... ({} bytes)", key.len())
}

/// Labels a client set; the gateway's own mark is not counted against the cap.
pub(crate) fn client_label_count(labels: &HashMap<String, String>) -> usize {
    labels.len() - usize::from(labels.contains_key(DECLARED_PROVIDER_LABEL))
}

/// An update that does not grow the count passes, so a worker over the cap through labels
/// discovered at registration can still be updated; the queued merge holds the cap again.
fn validate_merged_labels(
    existing: &HashMap<String, String>,
    update: &HashMap<String, String>,
) -> Result<(), WorkerServiceError> {
    let merged = client_label_count(&merge_labels(existing, update));
    if merged > client_label_count(existing) && merged > MAX_WORKER_LABELS {
        return Err(bad_request(format!(
            "{merged} labels on the worker after this update ({} now, {} new); at most \
             {MAX_WORKER_LABELS} are accepted",
            client_label_count(existing),
            merged - client_label_count(existing)
        )));
    }
    Ok(())
}

fn validate_labels(labels: &HashMap<String, String>) -> Result<(), WorkerServiceError> {
    if client_label_count(labels) > MAX_WORKER_LABELS {
        return Err(bad_request(format!(
            "{} labels; at most {MAX_WORKER_LABELS} are accepted",
            client_label_count(labels)
        )));
    }
    for (key, value) in labels {
        if key.is_empty()
            || key.len() > MAX_LABEL_KEY_BYTES
            || !key.chars().all(|c| c.is_ascii_graphic())
        {
            return Err(bad_request(format!(
                "label key {} must be 1 to {MAX_LABEL_KEY_BYTES} printable ASCII characters \
                 without spaces",
                shown_key(key)
            )));
        }
        // Discovery and the health checker decide ownership and removal by these labels, so one set
        // here would hand a manual worker to a provider or forge a discovered worker's record.
        if key.starts_with(DISCOVERY_LABEL_PREFIX) {
            return Err(bad_request(format!(
                "label '{key}' is under '{DISCOVERY_LABEL_PREFIX}', a prefix reserved for \
                 worker discovery"
            )));
        }
        if key == SHADOW_LABEL && value.is_empty() {
            return Err(bad_request(format!(
                "label '{key}' must name the worker's set of shadow workers: with an empty name \
                 it would serve no client and get no copy"
            )));
        }
        if value.len() > MAX_LABEL_VALUE_BYTES || has_control_character(value) {
            return Err(bad_request(format!(
                "label '{key}' must be at most {MAX_LABEL_VALUE_BYTES} bytes without control \
                 characters"
            )));
        }
        let key_str = key.as_str();
        if WINDOW_LABELS.contains(&key_str) && !value.parse::<u64>().is_ok_and(|n| n >= 1) {
            return Err(bad_request(format!(
                "label '{key}' must be a positive count, not {value:?}"
            )));
        }
        if COUNT_LABELS.contains(&key_str) && !value.parse::<u64>().is_ok_and(|n| n >= 1) {
            return Err(bad_request(format!(
                "label '{key}' must be a positive integer, not {value:?}"
            )));
        }
        if BOOLEAN_LABELS.contains(&key_str) && value != "true" && value != "false" {
            return Err(bad_request(format!(
                "label '{key}' must be \"true\" or \"false\", not {value:?}"
            )));
        }
    }
    Ok(())
}

/// A discovered worker's spec and labels come from its discovery source, which overwrites any edit;
/// other fields can still be PATCHed and a DELETE stays allowed.
fn refuse_discovery_owned(worker: &dyn Worker) -> Result<(), WorkerServiceError> {
    match discovery_provider(worker) {
        Some(provider) => Err(WorkerServiceError::DiscoveryOwned {
            url: worker.redacted_url().to_string(),
            provider: provider.clone(),
        }),
        None => Ok(()),
    }
}

fn discovery_provider(worker: &dyn Worker) -> Option<&String> {
    worker.metadata().spec.labels.get(DISCOVERY_PROVIDER_LABEL)
}

/// Why a worker admin operation failed; each variant answers with its own HTTP status and code.
#[derive(Debug)]
pub enum WorkerServiceError {
    /// Worker with given ID was not found
    NotFound {
        worker_id: String,
    },
    DrainNotFound,
    DrainUnsupported,
    DrainReceiptsFull,
    /// Invalid worker ID format (expected UUID)
    InvalidId {
        raw: String,
        message: String,
    },
    /// Bad request (e.g., URL mismatch in PUT)
    BadRequest {
        message: String,
    },
    /// Worker with this URL already exists (duplicate POST)
    Conflict {
        url: String,
        worker_id: WorkerId,
    },
    RemovalInProgress {
        url: String,
        worker_id: WorkerId,
        drain_secs: u64,
    },
    StrictRemovalFenced {
        worker_id: WorkerId,
        drain_secs: u64,
    },
    /// `worker_id` is `None` when the registration in flight has no id to poll: a startup or
    /// discovery one, or a POST's before its reservation or after its release.
    CreateInProgress {
        url: String,
        worker_id: Option<WorkerId>,
    },
    /// A discovery provider owns the worker (a PUT, or a PATCH of labels, of a discovered worker)
    DiscoveryOwned {
        url: String,
        provider: String,
    },
    ProviderNotCompiled {
        url: String,
        family: &'static str,
        feature: &'static str,
    },
    /// Job queue not initialized
    QueueNotInitialized,
    /// Failed to submit job to queue
    QueueSubmitFailed {
        message: String,
    },
}

impl WorkerServiceError {
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::NotFound { .. } => "WORKER_NOT_FOUND",
            Self::DrainNotFound => "WORKER_DRAIN_NOT_FOUND",
            Self::DrainUnsupported => "WORKER_DRAIN_UNSUPPORTED",
            Self::DrainReceiptsFull => "WORKER_DRAIN_RECEIPTS_FULL",
            Self::InvalidId { .. } => "BAD_REQUEST",
            Self::BadRequest { .. } => "BAD_REQUEST",
            Self::Conflict { .. } => "WORKER_ALREADY_EXISTS",
            // The worker is still registered at the URL while it drains: the
            // code the window answered before; the message says what holds.
            Self::RemovalInProgress { .. } | Self::StrictRemovalFenced { .. } => {
                "WORKER_ALREADY_EXISTS"
            }
            Self::CreateInProgress { .. } => "WORKER_CREATE_IN_PROGRESS",
            Self::DiscoveryOwned { .. } => "WORKER_DISCOVERY_OWNED",
            Self::ProviderNotCompiled { .. } => "PROVIDER_NOT_COMPILED",
            Self::QueueNotInitialized => "INTERNAL_SERVER_ERROR",
            Self::QueueSubmitFailed { .. } => "INTERNAL_SERVER_ERROR",
        }
    }

    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::NotFound { .. } | Self::DrainNotFound => StatusCode::NOT_FOUND,
            Self::DrainUnsupported => StatusCode::CONFLICT,
            Self::DrainReceiptsFull => StatusCode::SERVICE_UNAVAILABLE,
            Self::InvalidId { .. } => StatusCode::BAD_REQUEST,
            Self::BadRequest { .. } => StatusCode::BAD_REQUEST,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::RemovalInProgress { .. } | Self::StrictRemovalFenced { .. } => {
                StatusCode::CONFLICT
            }
            Self::CreateInProgress { .. } => StatusCode::CONFLICT,
            Self::DiscoveryOwned { .. } => StatusCode::CONFLICT,
            Self::ProviderNotCompiled { .. } => StatusCode::BAD_REQUEST,
            Self::QueueNotInitialized => StatusCode::INTERNAL_SERVER_ERROR,
            Self::QueueSubmitFailed { .. } => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl std::fmt::Display for WorkerServiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound { worker_id } => write!(f, "Worker {worker_id} not found"),
            Self::DrainNotFound => f.write_str("Worker drain receipt not found"),
            Self::DrainUnsupported => f.write_str(
                "Strict removal requires one locally managed regular HTTP worker without Realtime support",
            ),
            Self::DrainReceiptsFull => f.write_str("The gateway cannot retain another worker drain receipt"),
            Self::InvalidId { raw, message } => {
                write!(
                    f,
                    "Invalid worker_id '{raw}' (expected UUID). Error: {message}"
                )
            }
            Self::BadRequest { message } => write!(f, "{message}"),
            Self::Conflict { url, worker_id } => {
                let id = worker_id.as_str();
                write!(
                    f,
                    "Worker already exists at URL '{url}' with ID {id}. \
                    Use PUT /workers/{id} to replace or PATCH /workers/{id} to update."
                )
            }
            Self::StrictRemovalFenced { worker_id, .. } => write!(
                f,
                "Worker registration {0} is permanently fenced for removal. PATCH remains blocked \
                 even if removal fails. Retry DELETE /workers/{0}?drain_mode=strict only if \
                 removal failed and this registration is still current.",
                worker_id.as_str()
            ),
            Self::RemovalInProgress {
                url,
                worker_id,
                drain_secs,
            } => {
                let id = worker_id.as_str();
                write!(
                    f,
                    "Worker at URL '{url}' with ID {id} is being removed; its removal drains \
                    it for {drain_secs}s, the worker's configured drain, before the URL is \
                    free. Retry once GET /workers/{id} answers 404 or its job status reads \
                    failed."
                )
            }
            Self::CreateInProgress {
                url,
                worker_id: Some(worker_id),
            } => {
                let id = worker_id.as_str();
                write!(
                    f,
                    "Worker creation already in progress for URL '{url}' with ID {id}. \
                    Poll GET /workers/{id}."
                )
            }
            Self::CreateInProgress {
                url,
                worker_id: None,
            } => write!(
                f,
                "Worker registration already in progress for URL '{url}', with no id to \
                poll yet. Retry once it has ended."
            ),
            Self::DiscoveryOwned { url, provider } => write!(
                f,
                "Worker '{url}' is owned by the '{provider}' discovery provider. \
                Its spec and labels come from its discovery source: change them there, \
                not with a PUT or a PATCH of labels."
            ),
            Self::ProviderNotCompiled {
                url,
                family,
                feature,
            } => write!(
                f,
                "Worker '{url}' targets the {family} provider, but this build carries no \
                 {family} router; rebuild with the `{feature}` Cargo feature to admit it."
            ),
            Self::QueueNotInitialized => write!(f, "Job queue not initialized"),
            Self::QueueSubmitFailed { message } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for WorkerServiceError {}

impl IntoResponse for WorkerServiceError {
    fn into_response(self) -> Response {
        let retry_after = match &self {
            Self::RemovalInProgress { drain_secs, .. }
            | Self::StrictRemovalFenced { drain_secs, .. } => {
                Some(http::HeaderValue::from((*drain_secs).max(1)))
            }
            _ => None,
        };
        let error = WorkerErrorResponse {
            error: self.to_string(),
            code: self.error_code().to_string(),
        };
        let mut response = (self.status_code(), Json(error)).into_response();
        if let Some(retry_after) = retry_after {
            response
                .headers_mut()
                .insert(http::header::RETRY_AFTER, retry_after);
        }
        response
    }
}

/// Result of creating a worker (async job submission)
#[derive(Debug)]
pub struct CreateWorkerResult {
    pub worker_id: WorkerId,
    pub url: String,
    pub location: String,
}

impl IntoResponse for CreateWorkerResult {
    fn into_response(self) -> Response {
        let response = json!({
            "status": "accepted",
            "worker_id": self.worker_id.as_str(),
            "url": self.url,
            "location": self.location,
            "message": "Worker addition queued for background processing"
        });
        AuditResource::name(
            (
                StatusCode::ACCEPTED,
                [(http::header::LOCATION, self.location)],
                Json(response),
            )
                .into_response(),
            self.worker_id.as_str(),
        )
    }
}

/// Result of deleting a worker (async job submission)
#[derive(Debug)]
pub struct DeleteWorkerResult {
    pub worker_id: WorkerId,
    pub url: String,
    pub drain: Option<DrainReceipt>,
}

impl IntoResponse for DeleteWorkerResult {
    fn into_response(self) -> Response {
        let mut response = json!({
            "status": "accepted",
            "worker_id": self.worker_id.as_str(),
            "message": "Worker removal queued for background processing"
        });
        if let Some(drain) = self.drain {
            response["drain"] = json!(drain);
        }
        AuditResource::name(
            (StatusCode::ACCEPTED, Json(response)).into_response(),
            self.worker_id.as_str(),
        )
    }
}

/// Result of updating a worker (async job submission)
#[derive(Debug)]
pub struct UpdateWorkerResult {
    pub worker_id: WorkerId,
    pub url: String,
}

impl IntoResponse for UpdateWorkerResult {
    fn into_response(self) -> Response {
        let response = json!({
            "status": "accepted",
            "worker_id": self.worker_id.as_str(),
            "message": "Worker update queued for background processing"
        });
        AuditResource::name(
            (StatusCode::ACCEPTED, Json(response)).into_response(),
            self.worker_id.as_str(),
        )
    }
}

#[derive(Debug)]
pub struct ListWorkersResult {
    pub workers: Vec<WorkerInfo>,
    pub total: usize,
    pub prefill_count: usize,
    pub decode_count: usize,
    pub regular_count: usize,
}

impl IntoResponse for ListWorkersResult {
    fn into_response(self) -> Response {
        #[derive(serde::Serialize)]
        struct Body {
            workers: Vec<WorkerInfo>,
            total: usize,
            stats: Stats,
        }
        #[derive(serde::Serialize)]
        struct Stats {
            prefill_count: usize,
            decode_count: usize,
            regular_count: usize,
        }
        Json(Body {
            workers: self.workers.into_iter().map(redacted).collect(),
            total: self.total,
            stats: Stats {
                prefill_count: self.prefill_count,
                decode_count: self.decode_count,
                regular_count: self.regular_count,
            },
        })
        .into_response()
    }
}

/// A worker's info answered as JSON, with its address redacted.
pub struct GetWorkerResponse(pub WorkerInfo);

impl IntoResponse for GetWorkerResponse {
    fn into_response(self) -> Response {
        Json(redacted(self.0)).into_response()
    }
}

/// Serves the admin API's worker requests: validates them, reads the registry and queues the jobs
/// that register, update and remove workers.
pub struct WorkerService {
    worker_registry: Arc<WorkerRegistry>,
    job_queue: Arc<std::sync::OnceLock<Arc<JobQueue>>>,
    router_config: RouterConfig,
    drain_receipts: Arc<DrainReceiptStore>,
}

impl WorkerService {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        job_queue: Arc<std::sync::OnceLock<Arc<JobQueue>>>,
        router_config: RouterConfig,
    ) -> Self {
        Self::with_gateway_instance(worker_registry, job_queue, router_config, Uuid::now_v7())
    }

    pub(crate) fn with_gateway_instance(
        worker_registry: Arc<WorkerRegistry>,
        job_queue: Arc<std::sync::OnceLock<Arc<JobQueue>>>,
        router_config: RouterConfig,
        gateway_instance_id: Uuid,
    ) -> Self {
        Self {
            worker_registry,
            job_queue,
            router_config,
            drain_receipts: Arc::new(DrainReceiptStore::new(gateway_instance_id)),
        }
    }

    /// The worker id `raw` names; [`WorkerServiceError::InvalidId`] when `raw` is not a UUID.
    pub fn parse_worker_id(raw: &str) -> Result<WorkerId, WorkerServiceError> {
        Uuid::parse_str(raw)
            .map(|_| WorkerId::from_string(raw.to_string()))
            .map_err(|e| WorkerServiceError::InvalidId {
                raw: raw.to_string(),
                message: e.to_string(),
            })
    }

    fn get_job_queue(&self) -> Result<&Arc<JobQueue>, WorkerServiceError> {
        self.job_queue
            .get()
            .ok_or(WorkerServiceError::QueueNotInitialized)
    }

    pub async fn create_worker(
        &self,
        config: WorkerSpec,
    ) -> Result<CreateWorkerResult, WorkerServiceError> {
        validate_spec(&config, &self.router_config.effective_retry_config())?;
        validate_worker_url_request(&config.url)?;
        Self::require_provider_router(&config)?;

        if self.router_config.api_key.is_some() && config.api_key.is_none() {
            warn!(
                "Adding worker {} without an API key while the gateway has one configured: \
                the gateway's key ends at its auth middleware, so requests reach this worker \
                with no credential. If the worker requires a key (the gateway's or its own), \
                register it with that key explicitly.",
                Endpoint::redacted_str(&config.url)
            );
        }

        let worker_url = config.url.clone();
        let queue = self.get_job_queue()?;

        // A rank found by URL answers for the group, but not while a registration of the URL is in
        // flight: one that ended before the claim below would admit this POST over its ranks.
        let live = match self
            .worker_registry
            .get_id_by_url_or_reservation(&worker_url)
        {
            Some(id) => match self.worker_registry.get(&id) {
                Some(worker) => Some((id, worker)),
                None if add_worker_in_flight(queue, &worker_url)
                    || queue.has_registration_in_flight(&worker_url) =>
                {
                    return Err(WorkerServiceError::CreateInProgress {
                        url: config.redacted_url(),
                        worker_id: Some(id),
                    });
                }
                None => find_workers_by_url(&self.worker_registry, &worker_url)
                    .into_iter()
                    .max_by_key(|rank| {
                        (
                            rank.status() != WorkerStatus::Draining,
                            rank.metadata().health_config.drain_settle_secs,
                        )
                    })
                    .map(|rank| (id, rank)),
            },
            None => None,
        };
        if let Some((worker_id, existing)) = live {
            let url = config.redacted_url();
            return Err(if existing.status() == WorkerStatus::Draining {
                WorkerServiceError::RemovalInProgress {
                    url,
                    worker_id,
                    drain_secs: existing.metadata().health_config.drain_settle_secs,
                }
            } else {
                WorkerServiceError::Conflict { url, worker_id }
            });
        }

        let job = Job::AddWorker {
            config: Box::new(config),
            registration_mode: WorkerRegistrationMode::CreateOnly,
            asker: WorkerJobAsker::Api,
            expected_pool_tls_digest: None,
        };

        // The queue's claim comes before the reservation, so a POST refused here reserves nothing
        // and no id without a job behind it is left for a DELETE to mark.
        if !queue.claim_if_idle(&job) {
            let worker_id = self
                .worker_registry
                .get_id_by_url_or_reservation(&worker_url);
            return Err(WorkerServiceError::CreateInProgress {
                url: WorkerSpec::new(worker_url).redacted_url(),
                worker_id,
            });
        }

        // The stable id for the 202, reserved behind the claim. A mapping
        // found here has no job behind it: a reservation left over (a
        // data-parallel registration leaves its base URL's once its ranks are
        // registered under their own URLs). That group's removal gives it back: it is not adopted.
        self.worker_registry.release_reservation(&worker_url);
        let worker_id = self.worker_registry.reserve_id_for_url(&worker_url);

        queue.submit_claimed(job).await.map_err(|e| {
            // No 202 goes out, so nothing may keep this URL reserved (#1533).
            self.worker_registry
                .release_reservation_if_id(&worker_url, &worker_id);
            WorkerServiceError::QueueSubmitFailed { message: e }
        })?;

        let location = format!("/workers/{}", worker_id.as_str());

        Ok(CreateWorkerResult {
            worker_id,
            url: worker_url,
            location,
        })
    }

    fn require_provider_router(config: &WorkerSpec) -> Result<(), WorkerServiceError> {
        match provider_support::missing_router(config) {
            Some(missing) => Err(WorkerServiceError::ProviderNotCompiled {
                url: config.redacted_url(),
                family: missing.label,
                feature: missing.feature,
            }),
            None => Ok(()),
        }
    }

    /// Replace a worker by ID (full replace, re-runs registration workflow)
    pub async fn replace_worker(
        &self,
        worker_id_raw: &str,
        config: WorkerSpec,
    ) -> Result<UpdateWorkerResult, WorkerServiceError> {
        let worker_id = Self::parse_worker_id(worker_id_raw)?;

        let existing =
            self.worker_registry
                .get(&worker_id)
                .ok_or_else(|| WorkerServiceError::NotFound {
                    worker_id: worker_id_raw.to_string(),
                })?;
        // Checked before the body is validated: a discovered worker's own spec sent back carries
        // the reserved labels, and the useful answer is where to make the change.
        refuse_discovery_owned(existing.as_ref())?;
        let url = existing.url().to_string();
        let shown_url = existing.redacted_url();
        validate_spec(&config, &self.router_config.effective_retry_config())?;
        self.check_key_for(&url, config.api_key.as_deref())?;
        Self::require_provider_router(&config)?;

        if existing.is_dp_aware() {
            return Err(WorkerServiceError::BadRequest {
                message: format!(
                    "Worker '{shown_url}' belongs to a data-parallel group. \
                    PUT is not supported for data-parallel workers. \
                    Use DELETE + POST instead."
                ),
            });
        }

        if config.url != url {
            return Err(WorkerServiceError::BadRequest {
                message: "URL mismatch: a PUT carries the worker's URL exactly as it was \
                    registered (a read may show it shortened). URL changes are not \
                    supported via PUT. Use DELETE + POST instead."
                    .to_string(),
            });
        }

        // A replacement would share the Draining status and be served again inside the drain.
        if existing.status() == WorkerStatus::Draining {
            return Err(WorkerServiceError::RemovalInProgress {
                url: shown_url.to_string(),
                worker_id,
                drain_secs: existing.metadata().health_config.drain_settle_secs,
            });
        }

        // The job runs after the 202, so it is bound to this ID and revision: a concurrent DELETE,
        // DELETE + POST or second PUT must make its write fail.
        let job = Job::AddWorker {
            config: Box::new(config),
            registration_mode: WorkerRegistrationMode::ReplaceById {
                worker_id: worker_id.as_str().to_string(),
                expected_revision: existing.revision(),
            },
            asker: WorkerJobAsker::Api,
            expected_pool_tls_digest: None,
        };

        let job_queue = self.get_job_queue()?;
        job_queue
            .submit(job)
            .await
            .map_err(|e| WorkerServiceError::QueueSubmitFailed { message: e })?;

        Ok(UpdateWorkerResult { worker_id, url })
    }

    /// The counts reflect the returned (filtered) list, not the whole registry.
    pub fn list_workers(
        &self,
        model: Option<&str>,
        origin: Option<WorkerListOrigin>,
    ) -> ListWorkersResult {
        let mut worker_infos = Vec::new();
        let mut prefill_count = 0;
        let mut decode_count = 0;
        let mut regular_count = 0;

        for (worker_id, worker) in self.worker_registry.get_all_with_ids() {
            if let Some(model) = model {
                if !worker.supports_model(model) {
                    continue;
                }
            }
            if let Some(origin) = origin {
                let discovered = discovery_provider(worker.as_ref()).is_some();
                if discovered != (origin == WorkerListOrigin::Discovery) {
                    continue;
                }
            }
            match worker.worker_type() {
                WorkerType::Prefill => prefill_count += 1,
                WorkerType::Decode => decode_count += 1,
                WorkerType::Regular => regular_count += 1,
                WorkerType::Encode => {}
            }
            let mut info = worker_to_info(&worker);
            info.id = worker_id.as_str().to_string();
            worker_infos.push(info);
        }

        ListWorkersResult {
            total: worker_infos.len(),
            workers: worker_infos,
            prefill_count,
            decode_count,
            regular_count,
        }
    }

    pub fn get_worker(&self, worker_id_raw: &str) -> Result<GetWorkerResponse, WorkerServiceError> {
        let worker_id = Self::parse_worker_id(worker_id_raw)?;
        let job_queue = self.get_job_queue()?;

        if let Some(worker) = self.worker_registry.get(&worker_id) {
            let worker_url = worker.url().to_string();
            let mut worker_info = worker_to_info(&worker);
            worker_info.id = worker_id.as_str().to_string();
            if let Some(status) = job_queue.get_status(&worker_url) {
                worker_info.job_status = Some(status);
            }
            return Ok(GetWorkerResponse(worker_info));
        }

        // A failed registration has released its id; the queue keeps its failed status under the id
        // until finished statuses age out.
        let url = self.worker_registry.get_url_by_id(&worker_id);
        let in_flight = url.as_deref().and_then(|worker_url| {
            let status = job_queue.get_status(worker_url);
            let own = status.as_ref().is_some_and(|status| {
                status.job_type == Job::REGISTRATION_TYPE
                    && matches!(status.status.as_str(), "pending" | "processing")
            });
            // Another job's entry, or none, can stand there while the registration is counted. The
            // count is read last: read first, it can miss one that takes its slot meanwhile.
            if !own && job_queue.has_registration_in_flight(worker_url) {
                return Some(JobStatus::pending(Job::REGISTRATION_TYPE, worker_url));
            }
            status
        });
        let failed = || {
            job_queue
                .get_status(worker_id.as_str())
                .filter(|status| status.job_type == Job::REGISTRATION_TYPE)
        };
        if let Some(status) = in_flight.or_else(failed) {
            return Ok(GetWorkerResponse(WorkerInfo::pending(
                worker_id.as_str(),
                status.worker_url.clone(),
                Some(status),
            )));
        }

        // The read of the group's id answers with the least ready rank, so a client polling it
        // reads healthy once every rank is.
        let group = url.and_then(|url| {
            find_workers_by_url(&self.worker_registry, &url)
                .iter()
                .map(worker_to_info)
                .min_by_key(|rank| rank.is_healthy)
        });
        if let Some(mut worker_info) = group {
            worker_info.id = worker_id.as_str().to_string();
            return Ok(GetWorkerResponse(worker_info));
        }

        Err(WorkerServiceError::NotFound {
            worker_id: worker_id_raw.to_string(),
        })
    }

    /// Delete a worker by ID (submits async job)
    pub async fn delete_worker(
        &self,
        worker_id_raw: &str,
    ) -> Result<DeleteWorkerResult, WorkerServiceError> {
        let worker_id = Self::parse_worker_id(worker_id_raw)?;

        let url = self
            .worker_registry
            .get_url_by_id(&worker_id)
            .ok_or_else(|| WorkerServiceError::NotFound {
                worker_id: worker_id_raw.to_string(),
            })?;
        let job_queue = self.get_job_queue()?;

        // An id with no worker is a group's, or a POST's still in flight: removing that cancels its
        // job, which releases the id and the URL when it ends.
        let mut in_flight = false;
        // Watch before the worker lookup so a registration acquiring this id and ending mid-read
        // is not missed, without mistaking a later worker adopting a reserved id for it.
        let active = job_queue.active_registration_ids(&url);
        let acquisition_watch = (!active.is_empty())
            .then_some(active)
            .and_then(|admissions| {
                job_queue.host().and_then(|context| {
                    context
                        .workflow_engines
                        .get()
                        .map(|engines| engines.watch_acquisition(&worker_id, admissions))
                })
            });
        let mut has_worker = self.worker_registry.get(&worker_id).is_some();
        if !has_worker {
            #[cfg(test)]
            registration_hold::honour(&format!("cancel:{}", worker_id.as_str())).await;
            let ended = cancel_registration(job_queue, &url, &worker_id)
                .await
                .map_err(|message| WorkerServiceError::QueueSubmitFailed { message })?;
            if ended.is_none() {
                return Err(WorkerServiceError::NotFound {
                    worker_id: worker_id_raw.to_string(),
                });
            }
            in_flight = job_queue.has_registration_in_flight(&url);
            if !in_flight
                && acquisition_watch
                    .as_ref()
                    .is_some_and(AcquisitionWatch::acquired)
            {
                has_worker =
                    self.worker_registry.origin_of(&worker_id) == Some(WorkerOrigin::Local);
            }
        }
        drop(acquisition_watch);

        #[cfg(test)]
        registration_hold::honour(worker_id.as_str()).await;
        // While a registration is in flight, the ranks can be its own. The removal waits for its
        // end, and then takes the group if it is this id's.
        let standing = if in_flight {
            Vec::new()
        } else {
            find_workers_by_url(&self.worker_registry, &url)
        };
        // The removal is pinned by id at no revision: a worker rebuilt under its id meanwhile still
        // goes, one registered under a fresh id stays.
        let mut entries = standing
            .into_iter()
            .filter_map(|worker| {
                let id = self.worker_registry.get_id_by_url(worker.url())?;
                Some((id.as_str().to_string(), None))
            })
            .collect::<HashMap<String, Option<u64>>>();
        // Read after the ranks: once the id is given back, they are another registration's.
        let named = self.worker_registry.get_id_by_url_or_reservation(&url);
        if named.as_ref() != Some(&worker_id) {
            entries.clear();
        }
        entries.extend(in_flight.then(|| (WorkerRemovalRequest::group_pin(&worker_id), None)));
        // An id with no live worker and no registration in flight pins only its reservation so a
        // later registration that adopts the reserved id stays alive.
        if has_worker || in_flight {
            entries.insert(worker_id.as_str().to_string(), None);
        } else {
            entries.remove(worker_id.as_str());
            entries.insert(WorkerRemovalRequest::reservation_pin(&worker_id), None);
        }
        let job = Job::RemoveWorker {
            url: url.clone(),
            selection: RemovalSelection::ByUrl(Some(entries)),
            asker: WorkerJobAsker::Api,
        };
        // One removal per URL at a time: a second would find the worker draining and remove it
        // without the drain wait; this one is kept and runs after the one in flight.
        job_queue
            .submit_or_defer(job)
            .await
            .map_err(|message| WorkerServiceError::QueueSubmitFailed { message })?;

        Ok(DeleteWorkerResult {
            worker_id,
            url,
            drain: None,
        })
    }

    /// Queue removal of the observed registration. Acceptance is not a fence.
    pub async fn delete_worker_strict(
        &self,
        worker_id_raw: &str,
    ) -> Result<DeleteWorkerResult, WorkerServiceError> {
        let worker_id = Self::parse_worker_id(worker_id_raw)?;
        if !self.router_config.manages_regular_http_workers() {
            return Err(WorkerServiceError::DrainUnsupported);
        }
        let observation = self
            .worker_registry
            .observe_http_drain(&worker_id)
            .map_err(|error| match error {
                HttpDrainObservationError::NotFound => WorkerServiceError::NotFound {
                    worker_id: worker_id_raw.to_string(),
                },
                _ => WorkerServiceError::DrainUnsupported,
            })?;
        // Readiness can change in the queue. Don't install a permanent fence
        // if the settle sleep alone could exhaust the workflow step.
        if std::time::Duration::from_secs(observation.drain_settle_secs()) >= SETTLE_STEP_TIMEOUT {
            return Err(WorkerServiceError::BadRequest {
                message: format!(
                    "Strict removal requires health.drain_settle_secs below {} seconds",
                    SETTLE_STEP_TIMEOUT.as_secs()
                ),
            });
        }
        let job_queue = self.get_job_queue()?;
        let (target, url, gate) = observation.into_parts();
        let mut reservation = self
            .drain_receipts
            .reserve(&worker_id, gate)
            .ok_or(WorkerServiceError::DrainReceiptsFull)?;
        // Reuse evidence, not the submission: an earlier job may have failed.
        let job = Job::RemoveWorker {
            url: url.clone(),
            selection: RemovalSelection::Exact(target),
            asker: WorkerJobAsker::Api,
        };
        job_queue
            .submit_or_defer_with_requeue(job, || reservation.retain_on_drop())
            .await
            .map_err(|message| WorkerServiceError::QueueSubmitFailed { message })?;
        Ok(DeleteWorkerResult {
            drain: Some(reservation.commit()),
            worker_id,
            url,
        })
    }

    pub fn get_worker_drain(
        &self,
        gateway_instance_id: Uuid,
        receipt_id: Uuid,
    ) -> Result<DrainStatus, WorkerServiceError> {
        self.drain_receipts
            .lookup(gateway_instance_id, receipt_id)
            .ok_or(WorkerServiceError::DrainNotFound)
    }

    pub(crate) fn drain_receipts(&self) -> Arc<DrainReceiptStore> {
        Arc::clone(&self.drain_receipts)
    }

    fn check_key_for(&self, url: &str, key: Option<&str>) -> Result<(), WorkerServiceError> {
        let Some(key) = key else {
            return Ok(());
        };
        check_worker_key(url, None, !key.is_empty())
            .and_then(|()| {
                find_workers_by_url(&self.worker_registry, url)
                    .iter()
                    .try_for_each(|worker| {
                        BasicWorkerBuilder::check_replacement_key(worker.as_ref(), key)
                    })
            })
            .map_err(|why| bad_request(why.to_owned()))
    }

    /// Update a worker by ID (submits async job)
    pub async fn update_worker(
        &self,
        worker_id_raw: &str,
        update: WorkerUpdateRequest,
    ) -> Result<UpdateWorkerResult, WorkerServiceError> {
        let worker_id = Self::parse_worker_id(worker_id_raw)?;

        let url = self
            .worker_registry
            .get_url_by_id(&worker_id)
            .ok_or_else(|| WorkerServiceError::NotFound {
                worker_id: worker_id_raw.to_string(),
            })?;
        let worker = self.worker_registry.get_by_url(&url);
        if let Some(worker) = &worker {
            // An ordinary Draining registration remains patchable. Only a permanent
            // removal fence prevents replacing this registration.
            if self.worker_registry.http_registration_fenced(&worker_id) {
                return Err(WorkerServiceError::StrictRemovalFenced {
                    worker_id,
                    drain_secs: worker.metadata().health_config.drain_settle_secs,
                });
            }
        }
        // Decided before the body is validated, as for a PUT, so reserved labels sent to a
        // discovered worker are told where to make the change.
        if let (Some(_), Some(worker)) = (&update.labels, &worker) {
            refuse_discovery_owned(worker.as_ref())?;
        }
        validate_update(&update)?;
        update
            .check_grpc_key(&url)
            .map_err(|why| bad_request(why.to_owned()))?;
        self.check_key_for(&url, update.api_key.as_deref())?;
        if let (Some(labels), Some(worker)) = (&update.labels, &worker) {
            validate_merged_labels(&worker.metadata().spec.labels, labels)?;
        }
        let job = Job::UpdateWorker {
            url: url.clone(),
            update: Box::new(update),
            asker: WorkerJobAsker::Api,
        };
        let job_queue = self.get_job_queue()?;
        if worker.is_some() {
            job_queue
                .submit(job)
                .await
                .map_err(|e| WorkerServiceError::QueueSubmitFailed { message: e })?;
        } else {
            // An update job for a registration in flight would overwrite its queue entry and the
            // claim that keeps a second POST off the id; check and claim are one entry operation.
            let admitted = job_queue
                .submit_unless_registering(job)
                .await
                .map_err(|message| WorkerServiceError::QueueSubmitFailed { message })?;
            if !admitted {
                return Err(WorkerServiceError::CreateInProgress {
                    url: WorkerSpec::new(url).redacted_url(),
                    worker_id: Some(worker_id),
                });
            }
        }

        Ok(UpdateWorkerResult { worker_id, url })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/admin/worker_service/tests.rs"]
mod tests;
