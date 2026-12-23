use std::{collections::HashMap, sync::Arc};

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use openai_protocol::worker::{
    HealthCheckUpdate, WorkerErrorResponse, WorkerInfo, WorkerListOrigin, WorkerSpec, WorkerStatus,
    WorkerUpdateRequest,
};
use serde_json::json;
use smg_auth::AuditResource;
use smg_service_discovery::{DISCOVERY_LABEL_PREFIX, DISCOVERY_PROVIDER_LABEL};
use smg_worker::{
    health::manager::MAX_PROBE_DELAY,
    identity::{
        basic::{merge_labels, worker_to_info, Worker, WorkerType},
        endpoint::Endpoint,
        metadata::check_worker_key,
    },
    jobs::{
        queue::{QueueJob, RemovalPinSnapshot},
        WorkerJobAsker,
    },
    labels::has_control_character,
    registry::WorkerId,
    workflow::find_workers_by_url,
};
use tracing::warn;

use crate::{
    config::{
        unused_credentials_warning, validate_worker_url, validation::ConfigValidator,
        CircuitBreakerConfig, RouterConfig,
    },
    routers::{
        common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder,
        provider_support,
    },
    workflow::{
        job_queue::{
            add_worker_in_flight, cancel_registration, classify_attempt_reservation,
            published_pins_for_attempt, AttemptReservationState, CancelRegistrationOutcome,
        },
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
/// probe interval and a probe timeout the health schedule can hold; breaker
/// overrides at the floors of the global settings. A violation is a
/// `400 Bad Request` naming the field.
fn validate_spec(spec: &WorkerSpec) -> Result<(), WorkerServiceError> {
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
    // A given zero is refused whatever the breaker's switches say; an override left out passes.
    let breaker = &spec.resilience;
    ConfigValidator::validate_circuit_breaker(
        [
            "resilience.cb_failure_threshold",
            "resilience.cb_success_threshold",
            "resilience.cb_timeout_secs",
            "resilience.cb_window_secs",
        ],
        &CircuitBreakerConfig {
            failure_threshold: breaker.cb_failure_threshold.unwrap_or(1),
            success_threshold: breaker.cb_success_threshold.unwrap_or(1),
            timeout_duration_secs: breaker.cb_timeout_secs.unwrap_or(1),
            window_duration_secs: breaker.cb_window_secs.unwrap_or(1),
        },
    )
    .map_err(|e| bad_request(e.to_string()))?;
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

/// An update that does not grow the count passes, so a worker over the cap through labels
/// discovered at registration can still be updated; the queued merge holds the cap again.
fn validate_merged_labels(
    existing: &HashMap<String, String>,
    update: &HashMap<String, String>,
) -> Result<(), WorkerServiceError> {
    let merged = merge_labels(existing, update).len();
    if merged > existing.len() && merged > MAX_WORKER_LABELS {
        return Err(bad_request(format!(
            "{merged} labels on the worker after this update ({} now, {} new); at most \
             {MAX_WORKER_LABELS} are accepted",
            existing.len(),
            merged - existing.len()
        )));
    }
    Ok(())
}

fn validate_labels(labels: &HashMap<String, String>) -> Result<(), WorkerServiceError> {
    if labels.len() > MAX_WORKER_LABELS {
        return Err(bad_request(format!(
            "{} labels; at most {MAX_WORKER_LABELS} are accepted",
            labels.len()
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
    NotFound { worker_id: String },
    /// Invalid worker ID format (expected UUID)
    InvalidId { raw: String, message: String },
    /// Bad request (e.g., URL mismatch in PUT)
    BadRequest { message: String },
    /// Worker with this URL already exists (duplicate POST)
    Conflict { url: String, worker_id: WorkerId },
    RemovalInProgress {
        url: String,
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
    DiscoveryOwned { url: String, provider: String },
    ProviderNotCompiled {
        url: String,
        family: &'static str,
        feature: &'static str,
    },
    /// Job queue not initialized
    QueueNotInitialized,
    /// Failed to submit job to queue
    QueueSubmitFailed { message: String },
}

impl WorkerServiceError {
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::NotFound { .. } => "WORKER_NOT_FOUND",
            Self::InvalidId { .. } => "BAD_REQUEST",
            Self::BadRequest { .. } => "BAD_REQUEST",
            Self::Conflict { .. } => "WORKER_ALREADY_EXISTS",
            // The worker is still registered at the URL while it drains: the
            // code the window answered before; the message says what holds.
            Self::RemovalInProgress { .. } => "WORKER_ALREADY_EXISTS",
            Self::CreateInProgress { .. } => "WORKER_CREATE_IN_PROGRESS",
            Self::DiscoveryOwned { .. } => "WORKER_DISCOVERY_OWNED",
            Self::ProviderNotCompiled { .. } => "PROVIDER_NOT_COMPILED",
            Self::QueueNotInitialized => "INTERNAL_SERVER_ERROR",
            Self::QueueSubmitFailed { .. } => "INTERNAL_SERVER_ERROR",
        }
    }

    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::NotFound { .. } => StatusCode::NOT_FOUND,
            Self::InvalidId { .. } => StatusCode::BAD_REQUEST,
            Self::BadRequest { .. } => StatusCode::BAD_REQUEST,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::RemovalInProgress { .. } => StatusCode::CONFLICT,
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
        let retry_after = if let Self::RemovalInProgress { drain_secs, .. } = &self {
            Some(http::HeaderValue::from((*drain_secs).max(1)))
        } else {
            None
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
}

impl IntoResponse for DeleteWorkerResult {
    fn into_response(self) -> Response {
        let response = json!({
            "status": "accepted",
            "worker_id": self.worker_id.as_str(),
            "message": "Worker removal queued for background processing"
        });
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
}

impl WorkerService {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        job_queue: Arc<std::sync::OnceLock<Arc<JobQueue>>>,
        router_config: RouterConfig,
    ) -> Self {
        Self {
            worker_registry,
            job_queue,
            router_config,
        }
    }

    /// The worker id `raw` names; [`WorkerServiceError::InvalidId`] when `raw` is not a UUID.
    pub fn parse_worker_id(raw: &str) -> Result<WorkerId, WorkerServiceError> {
        uuid::Uuid::parse_str(raw)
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
        validate_spec(&config)?;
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
                None if add_worker_in_flight(queue, &worker_url) => {
                    return Err(WorkerServiceError::CreateInProgress {
                        url: worker_url,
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
        let Some(claim_token) = queue.claim_token_if_idle(&job) else {
            let worker_id = self
                .worker_registry
                .get_id_by_url_or_reservation(&worker_url);
            return Err(WorkerServiceError::CreateInProgress {
                url: WorkerSpec::new(worker_url).redacted_url(),
                worker_id,
            });
        };
        #[cfg(test)]
        tests::honour_create_worker_hold(
            &worker_url,
            tests::CreateWorkerHoldPoint::AfterClaimBeforeReserve,
        )
        .await;

        // The stable id for the 202, reserved behind the claim only while this claim still owns
        // the URL so a displaced caller cannot advance or later unbind a winner's reservation.
        let Some(reservation) = self.worker_registry.reserve_for_url_if(&worker_url, || {
            queue.owns_active_claim(&worker_url, job.job_type(), claim_token)
        }) else {
            queue.abandon_unsubmitted_claim(&worker_url, job.job_type(), claim_token);
            return Err(WorkerServiceError::QueueSubmitFailed {
                message: format!(
                    "Job claim for {} was displaced before reservation",
                    WorkerSpec::new(worker_url).redacted_url()
                ),
            });
        };
        let worker_id = reservation.id().clone();

        queue
            .submit_claimed_with_reservation(job, claim_token, reservation.clone())
            .await
            .map_err(|e| {
                // No 202 goes out, so nothing may keep this URL reserved (#1533).
                self.worker_registry.release_reservation_if_generation(
                    &worker_url,
                    &reservation,
                    || {},
                );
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
        validate_spec(&config)?;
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
        let in_flight = url
            .as_deref()
            .and_then(|worker_url| job_queue.get_status(worker_url));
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

        // Capture the active registration claim before reading the reservation so a pending POST
        // bumping its own generation in create_worker stays correlated with the same claim.
        let initial_claim = job_queue.active_registration_claim(&url);
        let initial_reservation = self
            .worker_registry
            .get_reservation_by_url(&url)
            .filter(|res| res.id() == &worker_id);
        #[cfg(test)]
        tests::honour_delete_worker_hold(&url, tests::DeleteWorkerHoldPoint::AfterInitialCapture)
            .await;

        // An id with no worker is a POST's registration still in flight; removing it cancels that
        // job, which releases the id and the URL when it ends.
        let initial_own_worker = self.worker_registry.get(&worker_id).is_some();
        let mut cancelled_pins: Option<RemovalPinSnapshot> = None;
        if !initial_own_worker {
            match cancel_registration(
                job_queue,
                &url,
                &worker_id,
                initial_claim,
                initial_reservation.as_ref(),
            )
            .await
            .map_err(|message| WorkerServiceError::QueueSubmitFailed { message })?
            {
                CancelRegistrationOutcome::Cancelled { published_pins } => {
                    cancelled_pins = Some(published_pins);
                }
                CancelRegistrationOutcome::Superseded => {
                    return Ok(DeleteWorkerResult { worker_id, url });
                }
                CancelRegistrationOutcome::NotInFlight => {}
            }
        }
        #[cfg(test)]
        tests::honour_delete_worker_hold(
            &url,
            tests::DeleteWorkerHoldPoint::BeforeCancelledRemoval,
        )
        .await;

        if let Some(pins) = cancelled_pins {
            let own_worker_belongs_to_attempt =
                if initial_own_worker || pins.contains_id(worker_id.as_str()) {
                    true
                } else if self.worker_registry.get(&worker_id).is_some() {
                    if initial_reservation.is_some() {
                        let current_claim = job_queue.active_registration_claim(&url);
                        let current = self.worker_registry.get_reservation_by_url(&url);
                        matches!(
                            classify_attempt_reservation(
                                job_queue,
                                &worker_id,
                                initial_claim,
                                initial_reservation.as_ref(),
                                current_claim,
                                current.as_ref(),
                            ),
                            AttemptReservationState::SameAttempt
                        )
                    } else {
                        true
                    }
                } else {
                    false
                };
            if !own_worker_belongs_to_attempt && pins.is_empty() {
                return Ok(DeleteWorkerResult { worker_id, url });
            }
            let job = Self::removal_job_for_snapshot(
                &url,
                &worker_id,
                pins,
                own_worker_belongs_to_attempt,
            );
            job_queue
                .submit_or_defer(job)
                .await
                .map_err(|message| WorkerServiceError::QueueSubmitFailed { message })?;
            return Ok(DeleteWorkerResult { worker_id, url });
        }

        // The removal is pinned by id at no revision: a worker rebuilt under its id meanwhile still
        // goes, one registered under a fresh id stays.
        let found_workers = find_workers_by_url(&self.worker_registry, &url);
        let saw_own_worker = found_workers.iter().any(|worker| worker.url() == url)
            && self
                .worker_registry
                .get_id_by_url_or_reservation(&url)
                .as_ref()
                == Some(&worker_id);
        #[cfg(test)]
        tests::honour_delete_worker_hold(&url, tests::DeleteWorkerHoldPoint::AfterFindWorkers)
            .await;
        let mut entries = found_workers
            .into_iter()
            .filter_map(|worker| {
                let id = self.worker_registry.get_id_by_url(worker.url())?;
                Some((id.as_str().to_string(), None))
            })
            .collect::<HashMap<String, Option<u64>>>();
        let has_own_worker =
            initial_own_worker || saw_own_worker || self.worker_registry.get(&worker_id).is_some();
        let job = if initial_reservation.is_some() {
            let current_claim = job_queue.active_registration_claim(&url);
            let current = self.worker_registry.get_reservation_by_url(&url);
            match classify_attempt_reservation(
                job_queue,
                &worker_id,
                initial_claim,
                initial_reservation.as_ref(),
                current_claim,
                current.as_ref(),
            ) {
                AttemptReservationState::SameAttempt => {
                    // The named worker's own id, not one read back through the URL: a registration
                    // landing at the URL between the two reads is not this request's to remove. A
                    // group's base id names only a reusable reservation, so ranks are pinned alone.
                    if entries.is_empty() || has_own_worker {
                        entries.insert(worker_id.as_str().to_string(), None);
                    }
                    Job::RemoveWorker {
                        url: url.clone(),
                        expected_revisions: Some(entries),
                        asker: WorkerJobAsker::Api,
                    }
                }
                AttemptReservationState::Released => {
                    let pins = published_pins_for_attempt(
                        job_queue,
                        initial_claim,
                        initial_reservation.as_ref(),
                    );
                    let owns_base_id = initial_own_worker || pins.contains_id(worker_id.as_str());
                    if !owns_base_id && pins.is_empty() {
                        return Ok(DeleteWorkerResult { worker_id, url });
                    }
                    Self::removal_job_for_snapshot(&url, &worker_id, pins, owns_base_id)
                }
                AttemptReservationState::Superseded => {
                    return Ok(DeleteWorkerResult { worker_id, url });
                }
            }
        } else {
            if entries.is_empty() || has_own_worker {
                entries.insert(worker_id.as_str().to_string(), None);
            }
            Job::RemoveWorker {
                url: url.clone(),
                expected_revisions: Some(entries),
                asker: WorkerJobAsker::Api,
            }
        };
        // One removal per URL at a time: a second would find the worker draining and remove it
        // without the drain wait; this one is kept and runs after the one in flight.
        job_queue
            .submit_or_defer(job)
            .await
            .map_err(|message| WorkerServiceError::QueueSubmitFailed { message })?;

        Ok(DeleteWorkerResult { worker_id, url })
    }

    fn removal_job_for_snapshot(
        url: &str,
        worker_id: &WorkerId,
        pins: RemovalPinSnapshot,
        has_own_worker: bool,
    ) -> Job {
        if pins.is_empty() {
            Job::RemoveWorker {
                url: url.to_string(),
                expected_revisions: Some(HashMap::from([(worker_id.as_str().to_string(), None)])),
                asker: WorkerJobAsker::Api,
            }
        } else {
            let extra_revisions = (has_own_worker && !pins.contains_id(worker_id.as_str()))
                .then(|| HashMap::from([(worker_id.as_str().to_string(), None)]));
            Job::RemoveWorkerWithPins {
                url: url.to_string(),
                pins: vec![pins],
                extra_revisions,
                asker: WorkerJobAsker::Api,
            }
        }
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
pub(crate) mod tests;
