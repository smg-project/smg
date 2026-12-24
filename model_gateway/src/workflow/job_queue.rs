use std::{
    collections::HashMap,
    pin::pin,
    sync::{atomic::Ordering, Arc},
    time::Duration,
};

use async_trait::async_trait;
use dashmap::DashSet;
use openai_protocol::worker::{RuntimeType, WorkerSpec, WorkerType, WorkerUpdateRequest};
pub use queue::{JobOutcomeError, JobQueueConfig};
use smg_mcp::McpConfig;
use smg_worker::{
    identity::endpoint::{grpc_registration_url, Endpoint},
    jobs::{
        queue::{
            self, ClaimToken, FailureRecordMode, JobHost, JobRun, QueueJob, RemovalPinSnapshot,
            ReservationRun,
        },
        WorkerJob, WorkerJobAsker,
    },
    registry::{ReleaseReservationOutcome, Reservation, WorkerId},
};
use tracing::{debug, info, warn};
use wfaas::{
    StateStore, WorkflowData, WorkflowDefinition, WorkflowEngine, WorkflowError, WorkflowId,
    WorkflowInstanceId, WorkflowStatus,
};

use crate::{
    app_context::AppContext,
    config::{RouterConfig, RoutingMode},
    routers::common::snapshot::WorkerRegistry,
    workflow::{
        create_mcp_registration_workflow, create_mcp_workflow_data,
        create_tokenizer_registration_workflow, create_tokenizer_workflow_data,
        create_wasm_module_registration_workflow, create_wasm_registration_workflow_data,
        create_wasm_removal_workflow_data, create_worker_removal_workflow,
        create_worker_removal_workflow_data, create_worker_update_workflow,
        create_worker_update_workflow_data, create_worker_workflow_data, note_tokenizer_removed,
        registered_entries, registered_in, worker_events::finish_tokenizer_load,
        McpServerConfigRequest, TokenizerConfigRequest, TokenizerRemovalRequest,
        WasmModuleConfigRequest, WasmModuleRemovalRequest, WorkerRegistrationMode, WorkflowEngines,
    },
};

/// The worker crate's job queue, with the gateway's application context as its host.
pub type JobQueue = queue::JobQueue<AppContext>;

/// A job the gateway's queue runs: a change to workers, MCP servers, WASM modules or tokenizers.
#[derive(Debug, Clone)]
pub enum Job {
    AddWorker {
        config: Box<WorkerSpec>,
        registration_mode: WorkerRegistrationMode,
        asker: WorkerJobAsker,
        expected_pool_tls_digest: Option<[u8; 32]>,
    },
    UpdateWorker {
        url: String,
        update: Box<WorkerUpdateRequest>,
        asker: WorkerJobAsker,
    },
    RefreshWorkerLabels {
        url: String,
        asker: WorkerJobAsker,
    },
    RemoveWorker {
        url: String,
        /// Keyed by registry worker id; an id mapped to `None` is removed at any revision, and
        /// `None` removes every match unguarded.
        expected_revisions: Option<HashMap<String, Option<u64>>>,
        asker: WorkerJobAsker,
    },
    /// Pinned worker removal carrying immutable shared pin snapshots from the worker crate,
    /// deferring merge materialization until workflow execution.
    RemoveWorkerWithPins {
        url: String,
        pins: Vec<RemovalPinSnapshot>,
        extra_revisions: Option<HashMap<String, Option<u64>>>,
        asker: WorkerJobAsker,
    },
    InitializeWorkersFromConfig {
        router_config: Box<RouterConfig>,
    },
    InitializeMcpServers {
        mcp_config: Box<McpConfig>,
    },
    RegisterMcpServer {
        config: Box<McpServerConfigRequest>,
    },
    AddWasmModule {
        config: Box<WasmModuleConfigRequest>,
    },
    RemoveWasmModule {
        request: Box<WasmModuleRemovalRequest>,
    },
    AddTokenizer {
        config: Box<TokenizerConfigRequest>,
    },
    RemoveTokenizer {
        request: Box<TokenizerRemovalRequest>,
    },
}

impl Job {
    pub(crate) const ADD_TOKENIZER_TYPE: &str = "AddTokenizer";
    pub(crate) const REMOVE_TOKENIZER_TYPE: &str = "RemoveTokenizer";

    /// Returns the name of the job's kind, which the queue records in job status and logs.
    pub fn job_type(&self) -> &'static str {
        match self {
            Job::AddWorker { .. } => Self::REGISTRATION_TYPE,
            Job::UpdateWorker { .. } => WorkerJob::UPDATE_TYPE,
            Job::RefreshWorkerLabels { .. } => WorkerJob::REFRESH_LABELS_TYPE,
            Job::RemoveWorker { .. } | Job::RemoveWorkerWithPins { .. } => WorkerJob::REMOVAL_TYPE,
            Job::InitializeWorkersFromConfig { .. } => "InitializeWorkersFromConfig",
            Job::InitializeMcpServers { .. } => "InitializeMcpServers",
            Job::RegisterMcpServer { .. } => "RegisterMcpServer",
            Job::AddWasmModule { .. } => "AddWasmModule",
            Job::RemoveWasmModule { .. } => "RemoveWasmModule",
            Job::AddTokenizer { .. } => Self::ADD_TOKENIZER_TYPE,
            Job::RemoveTokenizer { .. } => Self::REMOVE_TOKENIZER_TYPE,
        }
    }

    /// Returns `worker_url` as a log line writes it: a worker address with any userinfo masked, and
    /// the names that are not addresses (MCP server, WASM module, tokenizer, `startup`) unchanged.
    pub fn shown_worker(job_type: &str, worker_url: &str) -> String {
        match job_type {
            "InitializeWorkersFromConfig"
            | "InitializeMcpServers"
            | "RegisterMcpServer"
            | "AddWasmModule"
            | "RemoveWasmModule"
            | Self::ADD_TOKENIZER_TYPE
            | Self::REMOVE_TOKENIZER_TYPE => worker_url.to_string(),
            _ => WorkerJob::shown_key(job_type, worker_url),
        }
    }

    fn workflow_label(worker_url: &str) -> String {
        Endpoint::redacted_str(worker_url)
    }

    /// Returns the key the queue tracks and logs the job under: the worker URL, MCP server name,
    /// WASM module id, tokenizer id, or `startup`.
    pub fn worker_url(&self) -> &str {
        match self {
            Job::AddWorker { config, .. } => &config.url,
            Job::UpdateWorker { url, .. } => url,
            Job::RefreshWorkerLabels { url, .. } => url,
            Job::RemoveWorker { url, .. } | Job::RemoveWorkerWithPins { url, .. } => url,
            Job::InitializeWorkersFromConfig { .. } => "startup",
            Job::InitializeMcpServers { .. } => "startup",
            Job::RegisterMcpServer { config } => &config.name,
            Job::AddWasmModule { config } => &config.uuid_string,
            Job::RemoveWasmModule { request } => &request.uuid_string,
            Job::AddTokenizer { config } => &config.id,
            Job::RemoveTokenizer { request } => &request.id,
        }
    }
}

impl QueueJob for Job {
    const REGISTRATION_TYPE: &'static str = WorkerJob::REGISTRATION_TYPE;

    fn job_type(&self) -> &'static str {
        self.job_type()
    }

    fn key(&self) -> &str {
        self.worker_url()
    }

    fn shown_key(job_type: &str, key: &str) -> String {
        Self::shown_worker(job_type, key)
    }

    fn is_removal(&self) -> bool {
        matches!(
            self,
            Self::RemoveWorker { .. } | Self::RemoveWorkerWithPins { .. }
        )
    }

    fn merge_removals(held: Self, newer: Self) -> Result<Self, (Self, Self)> {
        if !held.is_removal() || !newer.is_removal() || held.asker() != newer.asker() {
            return Err((held, newer));
        }
        let merge_extra = |base: Option<HashMap<String, Option<u64>>>,
                           added: Option<HashMap<String, Option<u64>>>| {
            match (base, added) {
                (None, other) | (other, None) => other,
                (Some(mut pins), Some(newer)) => {
                    for (id, revision) in newer {
                        pins.entry(id)
                            .and_modify(|pin| {
                                *pin = pin.zip(revision).map(|(one, other)| one.max(other));
                            })
                            .or_insert(revision);
                    }
                    Some(pins)
                }
            }
        };
        match (held, newer) {
            (
                Self::RemoveWorker {
                    url,
                    expected_revisions,
                    asker,
                },
                Self::RemoveWorker {
                    url: newer_url,
                    expected_revisions: newer_revisions,
                    asker: newer_asker,
                },
            ) => WorkerJob::merge_removals(
                WorkerJob::Remove {
                    url,
                    expected_revisions,
                    asker,
                },
                WorkerJob::Remove {
                    url: newer_url,
                    expected_revisions: newer_revisions,
                    asker: newer_asker,
                },
            )
            .map(Self::from)
            .map_err(|(held, newer)| (held.into(), newer.into())),
            (
                Self::RemoveWorkerWithPins {
                    url,
                    mut pins,
                    extra_revisions,
                    asker,
                },
                Self::RemoveWorkerWithPins {
                    pins: newer_pins,
                    extra_revisions: newer_extra,
                    ..
                },
            ) => {
                for snap in newer_pins {
                    if !snap.is_empty() && !pins.iter().any(|held| held.ptr_eq(&snap)) {
                        pins.push(snap);
                    }
                }
                Ok(Self::RemoveWorkerWithPins {
                    url,
                    pins,
                    extra_revisions: merge_extra(extra_revisions, newer_extra),
                    asker,
                })
            }
            (
                Self::RemoveWorkerWithPins {
                    url,
                    pins,
                    extra_revisions,
                    asker,
                },
                Self::RemoveWorker {
                    expected_revisions, ..
                },
            ) => Ok(match expected_revisions {
                None => Self::RemoveWorker {
                    url,
                    expected_revisions: None,
                    asker,
                },
                Some(newer_map) => Self::RemoveWorkerWithPins {
                    url,
                    pins,
                    extra_revisions: merge_extra(extra_revisions, Some(newer_map)),
                    asker,
                },
            }),
            (
                Self::RemoveWorker {
                    url,
                    expected_revisions,
                    asker,
                },
                Self::RemoveWorkerWithPins {
                    pins,
                    extra_revisions,
                    ..
                },
            ) => Ok(match expected_revisions {
                None => Self::RemoveWorker {
                    url,
                    expected_revisions: None,
                    asker,
                },
                Some(held_map) => Self::RemoveWorkerWithPins {
                    url,
                    pins,
                    extra_revisions: merge_extra(Some(held_map), extra_revisions),
                    asker,
                },
            }),
            (held, newer) => Err((held, newer)),
        }
    }

    fn asker(&self) -> Option<&WorkerJobAsker> {
        match self {
            Job::AddWorker { asker, .. }
            | Job::UpdateWorker { asker, .. }
            | Job::RefreshWorkerLabels { asker, .. }
            | Job::RemoveWorker { asker, .. }
            | Job::RemoveWorkerWithPins { asker, .. } => Some(asker),
            Job::InitializeWorkersFromConfig { .. }
            | Job::InitializeMcpServers { .. }
            | Job::RegisterMcpServer { .. }
            | Job::AddWasmModule { .. }
            | Job::RemoveWasmModule { .. }
            | Job::AddTokenizer { .. }
            | Job::RemoveTokenizer { .. } => None,
        }
    }

    fn registration_mode(&self) -> Option<&WorkerRegistrationMode> {
        match self {
            Job::AddWorker {
                registration_mode, ..
            } => Some(registration_mode),
            _ => None,
        }
    }
}

impl From<WorkerJob> for Job {
    fn from(job: WorkerJob) -> Self {
        match job {
            WorkerJob::Add {
                spec,
                mode,
                asker,
                expected_pool_tls_digest,
            } => Self::AddWorker {
                config: spec,
                registration_mode: mode,
                asker,
                expected_pool_tls_digest,
            },
            WorkerJob::Update { url, update, asker } => Self::UpdateWorker { url, update, asker },
            WorkerJob::RefreshLabels { url, asker } => Self::RefreshWorkerLabels { url, asker },
            WorkerJob::Remove {
                url,
                expected_revisions,
                asker,
            } => Self::RemoveWorker {
                url,
                expected_revisions,
                asker,
            },
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CleanupRemoval {
    Queued,
    Behind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CancelRegistrationOutcome {
    Cancelled { published_pins: RemovalPinSnapshot },
    NotInFlight,
    Superseded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttemptReservationState {
    SameAttempt,
    Released,
    Superseded,
}

/// Classifies whether the URL's current claim and reservation still belong to the captured
/// registration attempt, were released by that attempt, or were replaced by a newer attempt.
pub(crate) fn classify_attempt_reservation(
    queue: &JobQueue,
    worker_id: &WorkerId,
    initial_claim: Option<ClaimToken>,
    initial_reservation: Option<&Reservation>,
    current_claim: Option<ClaimToken>,
    current_reservation: Option<&Reservation>,
) -> AttemptReservationState {
    if current_claim.is_some() && current_claim != initial_claim {
        return AttemptReservationState::Superseded;
    }
    let Some(current) = current_reservation else {
        return if initial_reservation.is_some() {
            AttemptReservationState::Released
        } else {
            AttemptReservationState::SameAttempt
        };
    };
    if current.id() != worker_id {
        return AttemptReservationState::Superseded;
    }
    let Some(initial) = initial_reservation else {
        return AttemptReservationState::SameAttempt;
    };
    if current == initial {
        return AttemptReservationState::SameAttempt;
    }
    let Some(claim) = initial_claim else {
        return AttemptReservationState::Superseded;
    };
    match queue.reservation_for_claim(claim) {
        Some(bound) if bound == *current => AttemptReservationState::SameAttempt,
        Some(_) => AttemptReservationState::Superseded,
        None if current_claim == Some(claim) => AttemptReservationState::SameAttempt,
        None => AttemptReservationState::Superseded,
    }
}

pub(crate) fn published_pins_for_attempt(
    queue: &JobQueue,
    claim: Option<ClaimToken>,
    reservation: Option<&Reservation>,
) -> RemovalPinSnapshot {
    match claim {
        Some(token) => {
            let pins = queue.published_pins_for_claim(token);
            if !pins.is_empty() {
                return pins;
            }
            queue
                .reservation_for_claim(token)
                .map(|res| queue.published_pins_for_reservation(&res))
                .unwrap_or_default()
        }
        None => reservation
            .map(|res| queue.published_pins_for_reservation(res))
            .unwrap_or_default(),
    }
}

/// Attempts to cancel an in-flight `CreateOnly` registration for `worker_id` at `worker_url`.
pub(crate) async fn cancel_registration(
    queue: &JobQueue,
    worker_url: &str,
    worker_id: &WorkerId,
    initial_claim: Option<ClaimToken>,
    initial_reservation: Option<&Reservation>,
) -> Result<CancelRegistrationOutcome, String> {
    let Some(context) = queue.host() else {
        return Err(format!(
            "Job queue shutting down: {} dropped",
            AppContext::NAME
        ));
    };
    let classify = |current_claim: Option<ClaimToken>,
                    current_reservation: Option<&Reservation>| {
        if current_reservation.is_none()
            && initial_reservation.is_none()
            && context
                .worker_registry
                .get_id_by_url_or_reservation(worker_url)
                .as_ref()
                != Some(worker_id)
        {
            return AttemptReservationState::Superseded;
        }
        classify_attempt_reservation(
            queue,
            worker_id,
            initial_claim,
            initial_reservation,
            current_claim,
            current_reservation,
        )
    };
    let suppress_released = |claim: Option<ClaimToken>, res: Option<&Reservation>| {
        let target = claim
            .and_then(|token| queue.reservation_for_claim(token))
            .or_else(|| res.cloned());
        if let Some(target) = target.as_ref() {
            queue.suppress_failures_for_reservation(target);
        }
    };
    let initial_active_claim = queue.active_registration_claim(worker_url);
    let initial_active_res = context.worker_registry.get_reservation_by_url(worker_url);
    match classify(initial_active_claim, initial_active_res.as_ref()) {
        AttemptReservationState::Superseded => return Ok(CancelRegistrationOutcome::Superseded),
        AttemptReservationState::Released => {
            let released_claim = initial_active_claim.or(initial_claim);
            suppress_released(released_claim, initial_reservation);
            return Ok(CancelRegistrationOutcome::Cancelled {
                published_pins: published_pins_for_attempt(
                    queue,
                    released_claim,
                    initial_reservation,
                ),
            });
        }
        AttemptReservationState::SameAttempt => {}
    }
    let target_claim = initial_active_claim.or(initial_claim);
    let first_scan = cancel_registration_states(&context, worker_url, target_claim).await?;
    if first_scan.cancelled > 0 {
        let published_pins = published_pins_for_attempt(queue, target_claim, initial_reservation);
        return Ok(CancelRegistrationOutcome::Cancelled { published_pins });
    }
    if first_scan.upsert_running {
        return Ok(CancelRegistrationOutcome::NotInFlight);
    }
    let claim = queue.active_registration_claim(worker_url);
    let reservation = context.worker_registry.get_reservation_by_url(worker_url);
    match classify(claim, reservation.as_ref()) {
        AttemptReservationState::Superseded => return Ok(CancelRegistrationOutcome::Superseded),
        AttemptReservationState::Released => {
            let released_claim = claim.or(initial_claim);
            suppress_released(released_claim, initial_reservation);
            return Ok(CancelRegistrationOutcome::Cancelled {
                published_pins: published_pins_for_attempt(
                    queue,
                    released_claim,
                    initial_reservation,
                ),
            });
        }
        AttemptReservationState::SameAttempt => {}
    }
    let Some(claim_token) = claim else {
        return Ok(CancelRegistrationOutcome::NotInFlight);
    };
    let Some(reservation) = reservation else {
        return Ok(CancelRegistrationOutcome::NotInFlight);
    };
    // The job may have saved its state since the listing above: a second listing catches that, and
    // the job's own read after its save catches the rest.
    queue.set_claim_cancel_mark(claim_token);
    let second_scan =
        match cancel_registration_states(&context, worker_url, Some(claim_token)).await {
            Ok(found) => found,
            Err(message) => {
                queue.clear_claim_cancel_mark(claim_token);
                return Err(message);
            }
        };
    #[cfg(test)]
    tests::honour_cancel_scan_hold(worker_url).await;
    if second_scan.cancelled > 0 {
        queue.clear_claim_cancel_mark(claim_token);
        return Ok(CancelRegistrationOutcome::Cancelled {
            published_pins: published_pins_for_attempt(
                queue,
                Some(claim_token),
                Some(&reservation),
            ),
        });
    }
    if second_scan.upsert_running {
        queue.clear_claim_cancel_mark(claim_token);
        return Ok(CancelRegistrationOutcome::NotInFlight);
    }
    let current_claim = queue.active_registration_claim(worker_url);
    let current_reservation = context.worker_registry.get_reservation_by_url(worker_url);
    let effective_claim = initial_claim.or(Some(claim_token));
    let effective_res = initial_reservation.or(Some(&reservation));
    if current_claim == Some(claim_token) {
        match classify_attempt_reservation(
            queue,
            worker_id,
            effective_claim,
            effective_res,
            current_claim,
            current_reservation.as_ref(),
        ) {
            AttemptReservationState::SameAttempt => {
                return Ok(CancelRegistrationOutcome::Cancelled {
                    published_pins: published_pins_for_attempt(
                        queue,
                        Some(claim_token),
                        effective_res,
                    ),
                });
            }
            AttemptReservationState::Released => {
                suppress_released(Some(claim_token), effective_res);
                queue.clear_claim_cancel_mark(claim_token);
                return Ok(CancelRegistrationOutcome::Cancelled {
                    published_pins: published_pins_for_attempt(
                        queue,
                        Some(claim_token),
                        effective_res,
                    ),
                });
            }
            AttemptReservationState::Superseded => {
                queue.clear_claim_cancel_mark(claim_token);
                return Ok(CancelRegistrationOutcome::Superseded);
            }
        }
    }
    match classify_attempt_reservation(
        queue,
        worker_id,
        effective_claim,
        effective_res,
        current_claim,
        current_reservation.as_ref(),
    ) {
        AttemptReservationState::SameAttempt => {
            queue.clear_claim_cancel_mark(claim_token);
            Ok(CancelRegistrationOutcome::NotInFlight)
        }
        AttemptReservationState::Released => {
            let released_claim = current_claim.or(Some(claim_token));
            suppress_released(released_claim, effective_res);
            queue.clear_claim_cancel_mark(claim_token);
            Ok(CancelRegistrationOutcome::Cancelled {
                published_pins: published_pins_for_attempt(queue, released_claim, effective_res),
            })
        }
        AttemptReservationState::Superseded => {
            queue.clear_claim_cancel_mark(claim_token);
            Ok(CancelRegistrationOutcome::Superseded)
        }
    }
}

pub(crate) fn add_worker_in_flight(queue: &JobQueue, url: &str) -> bool {
    queue.get_status(url).is_some_and(|status| {
        status.job_type == Job::REGISTRATION_TYPE
            && matches!(status.status.as_str(), "pending" | "processing")
    })
}

fn workflow_engines(context: &AppContext) -> Result<&WorkflowEngines, String> {
    context
        .workflow_engines
        .get()
        .ok_or_else(|| "Workflow engines not initialized".to_string())
}

#[derive(Debug, PartialEq, Eq)]
struct RegistrationScan {
    cancelled: usize,
    upsert_running: bool,
}

async fn cancel_registration_states(
    context: &AppContext,
    worker_url: &str,
    target_claim: Option<ClaimToken>,
) -> Result<RegistrationScan, String> {
    let engine = &workflow_engines(context)?.worker_registration;
    let states = engine
        .state_store()
        .list_all()
        .await
        .map_err(|e| format!("Failed to list registration workflows: {e:?}"))?;
    let mut scan = RegistrationScan {
        cancelled: 0,
        upsert_running: false,
    };
    for state in states {
        if state.context.data.config.url != worker_url {
            continue;
        }
        if !matches!(
            state.context.data.registration_mode,
            WorkerRegistrationMode::CreateOnly
        ) {
            // A `PUT`'s registration (`ReplaceById`) owns no id without a
            // worker behind it, so it blocks no mark.
            scan.upsert_running |= matches!(
                state.context.data.registration_mode,
                WorkerRegistrationMode::Upsert
            ) && matches!(
                state.status,
                WorkflowStatus::Pending | WorkflowStatus::Running
            );
            continue;
        }
        if state.context.data.host_notes.claim_token != target_claim {
            continue;
        }
        match state.status {
            WorkflowStatus::Pending | WorkflowStatus::Running => {
                match engine.cancel_workflow_if_active(state.instance_id).await {
                    Ok(true) => scan.cancelled += 1,
                    Ok(false) => match engine.get_status(state.instance_id).await {
                        Ok(updated) if updated.status == WorkflowStatus::Cancelled => {
                            scan.cancelled += 1;
                        }
                        Ok(_) | Err(WorkflowError::NotFound(_)) => {}
                        Err(e) => {
                            return Err(format!(
                                "Failed to read registration workflow {}: {e:?}",
                                state.instance_id
                            ));
                        }
                    },
                    Err(WorkflowError::NotFound(_)) => {}
                    Err(e) => {
                        return Err(format!(
                            "Failed to cancel registration workflow {}: {e:?}",
                            state.instance_id
                        ));
                    }
                }
            }
            // Cancelled by an earlier DELETE; its job has not ended yet.
            WorkflowStatus::Cancelled => scan.cancelled += 1,
            WorkflowStatus::Completed | WorkflowStatus::Failed | WorkflowStatus::Paused => {}
        }
    }
    Ok(scan)
}

/// A `POST`'s job reads the id from the URL's mapping itself, since the reservation has no worker
/// behind it yet; other kinds own none, so a job of another kind at the URL cannot take the mark
/// a `DELETE` left for the `POST`'s job.
fn own_mark_id(job: &Job, registry: &WorkerRegistry) -> Option<WorkerId> {
    match job {
        Job::AddWorker {
            config,
            registration_mode: WorkerRegistrationMode::CreateOnly,
            ..
        } => registry.get_id_by_url_or_reservation(&config.url),
        _ => None,
    }
}

async fn queue_removal(
    context: &Arc<AppContext>,
    url: &str,
    entries: HashMap<String, u64>,
    asker: WorkerJobAsker,
) -> Result<CleanupRemoval, String> {
    let queue = context
        .worker_job_queue
        .get()
        .ok_or_else(|| "Worker job queue not initialized".to_string())?;
    let job = Job::RemoveWorker {
        url: url.to_string(),
        expected_revisions: Some(
            entries
                .into_iter()
                .map(|(id, revision)| (id, Some(revision)))
                .collect(),
        ),
        asker,
    };
    if let Some(claim_token) = queue.claim_token_if_idle(&job) {
        return queue
            .submit_claimed_with_token(job, claim_token)
            .await
            .map(|()| CleanupRemoval::Queued);
    }
    let submitted = queue.submit_or_defer(job).await?;
    Ok(if submitted {
        CleanupRemoval::Queued
    } else {
        CleanupRemoval::Behind
    })
}

/// Returns true when a `DELETE` ended this registration before its job had saved a workflow state.
fn take_mark(marks: &DashSet<WorkerId>, own_id: Option<&WorkerId>) -> bool {
    own_id.is_some_and(|id| marks.remove(id).is_some())
}

/// A job that gave up earlier would report a failure and free the URL while its run went on to
/// remove the worker.
fn removal_wait() -> Duration {
    run_bound(&create_worker_removal_workflow())
}

/// A job that gave up earlier would report a failure while its run went on to update the worker.
fn update_wait() -> Duration {
    run_bound(&create_worker_update_workflow())
}

fn wasm_registration_wait() -> Duration {
    run_bound(&create_wasm_module_registration_workflow())
}

fn mcp_registration_wait() -> Duration {
    run_bound(&create_mcp_registration_workflow())
}

fn tokenizer_registration_wait() -> Duration {
    run_bound(&create_tokenizer_registration_workflow())
}

/// A step counts at least once: the engine runs it once even under a policy of no attempts; backoff
/// between attempts is not counted.
fn run_bound<D: WorkflowData>(workflow: &WorkflowDefinition<D>) -> Duration {
    workflow
        .steps
        .iter()
        .map(|step| {
            let attempts = workflow.get_retry_policy(step).max_attempts.max(1);
            workflow.get_timeout(step) * attempts
        })
        .sum()
}

async fn start_run<D: WorkflowData, S: StateStore<D> + 'static>(
    engine: &WorkflowEngine<D, S>,
    workflow: &'static str,
    what: &str,
    label: &str,
    data: D,
) -> Result<WorkflowInstanceId, String> {
    let instance_id = engine
        .start_workflow(WorkflowId::new(workflow), data)
        .await
        .map_err(|e| format!("Failed to start {what} workflow: {e:?}"))?;
    debug!("Started {what} workflow for {label} (instance: {instance_id})");
    Ok(instance_id)
}

async fn run_workflow<D: WorkflowData, S: StateStore<D> + 'static>(
    engine: &WorkflowEngine<D, S>,
    workflow: &'static str,
    what: &str,
    label: &str,
    data: D,
    timeout: Duration,
) -> Result<String, String> {
    let instance_id = start_run(engine, workflow, what, label, data).await?;
    engine
        .wait_for_completion(instance_id, label, timeout)
        .await
}

/// A step's timeout cannot cut short a call that never yields, such as the WASM component compile.
async fn run_workflow_to_its_end<D: WorkflowData, S: StateStore<D> + 'static>(
    engine: &WorkflowEngine<D, S>,
    workflow: &'static str,
    what: &str,
    label: &str,
    data: D,
    slice: Duration,
) -> Result<String, String> {
    let instance_id = start_run(engine, workflow, what, label, data).await?;
    // No engine timeout: on one it drops the state of a run that just ended.
    let mut end = pin!(engine.wait_for_terminal_state(instance_id, label, Duration::MAX));
    let mut waited = Duration::ZERO;
    loop {
        match tokio::time::timeout(slice, &mut end).await {
            Ok(state) => return wfaas::completion_outcome(&state?, label),
            Err(_) => {
                waited += slice;
                warn!(
                    "{what} workflow for {label} still running after {}s (instance: {instance_id})",
                    waited.as_secs()
                );
            }
        }
    }
}

async fn run_worker_removal(
    context: &Arc<AppContext>,
    url: &str,
    expected_revisions: Option<HashMap<String, Option<u64>>>,
    asker: &WorkerJobAsker,
) -> Result<String, String> {
    let engines = workflow_engines(context)?;
    let workflow_data = create_worker_removal_workflow_data(
        url.to_string(),
        expected_revisions,
        Arc::clone(context),
        asker.clone(),
    );
    let instance_id = engines
        .worker_removal
        .start_workflow(WorkflowId::new("worker_removal"), workflow_data)
        .await
        .map_err(|e| format!("Failed to start worker removal workflow: {e:?}"))?;
    debug!(
        "Started worker removal workflow for {} (instance: {})",
        Endpoint::redacted_str(url),
        instance_id
    );
    engines
        .worker_removal
        .wait_for_completion(instance_id, &Job::workflow_label(url), removal_wait())
        .await
}

#[async_trait]
impl JobHost for AppContext {
    type Job = Job;
    const NAME: &'static str = "AppContext";

    fn mark_id(&self, job: &Job) -> Option<WorkerId> {
        own_mark_id(job, &self.worker_registry)
    }

    fn mark_reservation(&self, job: &Job) -> Option<Reservation> {
        match job {
            Job::AddWorker {
                config,
                registration_mode: WorkerRegistrationMode::CreateOnly,
                ..
            } => self.worker_registry.get_reservation_by_url(&config.url),
            _ => None,
        }
    }

    fn accepted(&self, job: &Job) {
        if let Job::AddTokenizer { config } = job {
            self.tokenizer_load_failures.load_started_job(
                &config.name,
                &config.id,
                (config.source.clone(), config.chat_template_path.clone()),
            );
        }
    }

    fn failed_with_id(&self, job: &Job, own_id: Option<&WorkerId>) {
        if let Job::AddWorker {
            config,
            registration_mode: WorkerRegistrationMode::CreateOnly,
            ..
        } = job
        {
            // Release before the failed status lets a retry reserve the address.
            if let Some(id) = own_id {
                self.worker_registry
                    .release_reservation_if_id(&config.url, id);
            }
        }
    }

    fn failed_with_reservation(
        &self,
        job: &Job,
        reservation: &Reservation,
        keep_failure: &mut dyn FnMut(FailureRecordMode),
    ) -> bool {
        let Job::AddWorker {
            config,
            registration_mode: WorkerRegistrationMode::CreateOnly,
            ..
        } = job
        else {
            keep_failure(FailureRecordMode::ReplaceOlderForUrl);
            return true;
        };
        match self.worker_registry.release_reservation_if_generation(
            &config.url,
            reservation,
            || keep_failure(FailureRecordMode::ReplaceOlderForUrl),
        ) {
            ReleaseReservationOutcome::Released => true,
            ReleaseReservationOutcome::WorkerLive | ReleaseReservationOutcome::NotReserved => {
                keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                true
            }
            ReleaseReservationOutcome::Rebound => {
                keep_failure(FailureRecordMode::KeepOtherIdsForUrl);
                true
            }
            ReleaseReservationOutcome::Superseded => false,
        }
    }

    fn release_unsubmitted(
        &self,
        job: &Job,
        reservation: &Reservation,
        before_release: &mut dyn FnMut(),
    ) -> bool {
        let Job::AddWorker {
            config,
            registration_mode: WorkerRegistrationMode::CreateOnly,
            ..
        } = job
        else {
            return false;
        };
        #[cfg(test)]
        tests::honour_release_unsubmitted_before(&config.url);
        let released = matches!(
            self.worker_registry.release_reservation_if_generation(
                &config.url,
                reservation,
                before_release,
            ),
            ReleaseReservationOutcome::Released
        );
        #[cfg(test)]
        tests::honour_release_unsubmitted_after(&config.url);
        released
    }

    async fn execute(self: &Arc<Self>, job: &Job, run: &JobRun<'_>) -> Result<String, String> {
        self.execute_with_marks(job, run, None).await
    }

    async fn execute_with_reservation(
        self: &Arc<Self>,
        job: &Job,
        run: &JobRun<'_>,
        reservation_run: &ReservationRun<'_>,
    ) -> Result<String, String> {
        self.execute_with_marks(job, run, Some(reservation_run))
            .await
    }
}

impl AppContext {
    async fn execute_with_marks(
        self: &Arc<Self>,
        job: &Job,
        run: &JobRun<'_>,
        reservation_run: Option<&ReservationRun<'_>>,
    ) -> Result<String, String> {
        let context = self;
        match job {
            Job::AddWorker {
                config,
                registration_mode,
                asker,
                expected_pool_tls_digest,
            } => {
                let create_only = matches!(registration_mode, WorkerRegistrationMode::CreateOnly);
                if create_only
                    && (reservation_run.is_some_and(ReservationRun::take_cancel_mark)
                        || take_mark(run.cancelled_before_start, run.own_id))
                {
                    run.ended_by_delete.store(true, Ordering::Relaxed);
                    return Err("Registration cancelled before it started".to_string());
                }
                let engines = workflow_engines(context)?;

                // The startup delay stands ahead of the run's first probe:
                // a wait that left it out would end that much before the run.
                let timeout_duration = Duration::from_secs(
                    context.router_config.worker_startup_timeout_secs
                        + context.router_config.worker_startup_delay_secs
                        + 30,
                );

                let mut workflow_data = create_worker_workflow_data(
                    (**config).clone(),
                    registration_mode.clone(),
                    Arc::clone(context),
                    asker.clone(),
                );
                workflow_data.expected_pool_tls_digest = *expected_pool_tls_digest;
                workflow_data.host_notes.claim_token =
                    reservation_run.map(ReservationRun::claim_token);
                let instance_id = engines
                    .worker_registration
                    .start_workflow(WorkflowId::new("worker_registration"), workflow_data)
                    .await
                    .map_err(|e| format!("Failed to start worker registration workflow: {e:?}"))?;
                // A DELETE between the read above and the state's save found no state to cancel and
                // left its mark: the workflow just started is cancelled here.
                if create_only
                    && (reservation_run.is_some_and(ReservationRun::take_cancel_mark)
                        || take_mark(run.cancelled_before_start, run.own_id))
                {
                    // The `DELETE` is answered already: whatever the cancel
                    // and the wait below return, a `DELETE` ended this job.
                    run.ended_by_delete.store(true, Ordering::Relaxed);
                    engines
                        .worker_registration
                        .cancel_workflow(instance_id)
                        .await
                        .map_err(|e| {
                            format!("Failed to cancel worker registration workflow: {e:?}")
                        })?;
                }

                debug!(
                    "Started worker registration workflow for {} (instance: {})",
                    Endpoint::redacted_str(&config.url),
                    instance_id
                );

                let label = Job::workflow_label(&config.url);
                let engine = &engines.worker_registration;
                // A POST's wait ends at the job's own deadline: the engine's timeout reclaims a
                // state that has just ended, and the cancel below needs it.
                let waited = if create_only {
                    tokio::time::timeout(
                        timeout_duration,
                        engine.wait_for_terminal_state(instance_id, &label, Duration::MAX),
                    )
                    .await
                } else {
                    Ok(engine
                        .wait_for_terminal_state(instance_id, &label, timeout_duration)
                        .await)
                };
                let (state, outcome) = match waited {
                    Ok(Ok(state)) => {
                        let outcome = wfaas::completion_outcome(&state, &label);
                        (state, outcome)
                    }
                    // No job cleans up after a cancelled registration that is not a POST's, so
                    // its run is left to finish.
                    Ok(Err(failure)) => return Err(failure),
                    // Left going, the run would register the worker under a job that already
                    // failed.
                    Err(_) => {
                        // The wait reads its run up to two seconds apart, and a cancel writes over
                        // any status: a run that completed after the last read keeps its end.
                        let completed = engine
                            .get_status(instance_id)
                            .await
                            .is_ok_and(|state| state.status == WorkflowStatus::Completed);
                        if completed {
                            let state = engine
                                .wait_for_terminal_state(instance_id, &label, timeout_duration)
                                .await?;
                            let outcome = wfaas::completion_outcome(&state, &label);
                            (state, outcome)
                        } else {
                            let waited_out = format!(
                                "Workflow timeout after {}s for {label}",
                                timeout_duration.as_secs()
                            );
                            engine.cancel_workflow(instance_id).await.map_err(|e| {
                                format!("{waited_out}; its run could not be cancelled: {e:?}")
                            })?;
                            let state = engine
                                .wait_for_terminal_state(instance_id, &label, timeout_duration)
                                .await
                                .map_err(|e| {
                                    format!("{waited_out}; its cancelled run did not end: {e}")
                                })?;
                            (state, Err(format!("{waited_out}; its run was cancelled")))
                        }
                    }
                };
                // A POST's registration that put its worker in the registry
                // and did not finish (a DELETE's cancel landing after the
                // registry step, a later step's failure) leaves no worker
                // behind: it goes out through the removal job, as a DELETE of
                // a live worker sends it. A startup or discovery registration
                // is its own pass's to reconcile.
                match outcome {
                    Err(failure) if create_only => {
                        if state.status == WorkflowStatus::Cancelled {
                            run.ended_by_delete.store(true, Ordering::Relaxed);
                        }
                        // A worker registered or replaced since is not this job's to remove, and
                        // the step record alone can be read before the step's end.
                        let entries = registered_entries(&context.worker_registry, &state);
                        Err(if entries.is_empty() {
                            if registered_in(&state) {
                                format!(
                                    "{failure}; its workers were registered and are no longer \
                                    the entries under their URLs (removed or replaced since)"
                                )
                            } else {
                                failure
                            }
                        } else {
                            let asker = if state.status == WorkflowStatus::Cancelled {
                                WorkerJobAsker::Api
                            } else {
                                asker.clone()
                            };
                            match queue_removal(context, &config.url, entries, asker).await {
                                Ok(CleanupRemoval::Queued) => format!(
                                    "{failure}; its workers were registered and leave through \
                                    a queued removal"
                                ),
                                Ok(CleanupRemoval::Behind) => format!(
                                    "{failure}; its workers were registered and leave through \
                                    a removal queued behind the one in flight"
                                ),
                                Err(submit) => format!(
                                    "{failure}; its workers were registered and their removal \
                                    could not be queued: {submit}"
                                ),
                            }
                        })
                    }
                    outcome => outcome,
                }
            }
            Job::UpdateWorker { url, update, asker } => {
                let engines = workflow_engines(context)?;

                let workflow_data = create_worker_update_workflow_data(
                    url.to_string(),
                    (**update).clone(),
                    Arc::clone(context),
                    asker.clone(),
                );

                run_workflow(
                    &engines.worker_update,
                    "worker_update",
                    "worker update",
                    &Job::workflow_label(url),
                    workflow_data,
                    update_wait(),
                )
                .await
            }
            Job::RefreshWorkerLabels { url, asker } => {
                let engines = workflow_engines(context)?;

                let mut workflow_data = create_worker_update_workflow_data(
                    url.to_string(),
                    WorkerUpdateRequest {
                        priority: None,
                        cost: None,
                        labels: None,
                        api_key: None,
                        health: None,
                    },
                    Arc::clone(context),
                    asker.clone(),
                );
                workflow_data.refresh_discovered_labels = true;

                run_workflow(
                    &engines.worker_update,
                    "worker_update",
                    "worker label refresh",
                    &Job::workflow_label(url),
                    workflow_data,
                    update_wait(),
                )
                .await
            }
            Job::RemoveWorker {
                url,
                expected_revisions,
                asker,
            } => run_worker_removal(context, url, expected_revisions.clone(), asker).await,
            Job::RemoveWorkerWithPins {
                url,
                pins,
                extra_revisions,
                asker,
            } => {
                let merged = match (extra_revisions, pins.as_slice()) {
                    (None, [single]) => single.to_map(),
                    (extra, _) => {
                        let mut map = extra.clone().unwrap_or_default();
                        for snap in pins {
                            if let Some(entries) = snap.as_map() {
                                for id in entries.keys() {
                                    map.insert(id.clone(), None);
                                }
                            }
                        }
                        map
                    }
                };
                run_worker_removal(context, url, Some(merged), asker).await
            }
            Job::AddWasmModule { config } => {
                let engines = workflow_engines(context)?;

                let workflow_data =
                    create_wasm_registration_workflow_data(*config.clone(), Arc::clone(context));

                run_workflow_to_its_end(
                    &engines.wasm_registration,
                    "wasm_module_registration",
                    "WASM module registration",
                    &config.descriptor.name,
                    workflow_data,
                    wasm_registration_wait(),
                )
                .await
            }
            Job::RemoveWasmModule { request } => {
                let engines = workflow_engines(context)?;

                let workflow_data =
                    create_wasm_removal_workflow_data(*request.clone(), Arc::clone(context));

                run_workflow(
                    &engines.wasm_removal,
                    "wasm_module_removal",
                    "WASM module removal",
                    &request.module_uuid.to_string(),
                    workflow_data,
                    Duration::from_secs(60), // 1 minute
                )
                .await
            }
            Job::InitializeWorkersFromConfig { router_config } => {
                let mut worker_count = 0;

                let workers: Vec<(String, &str, Option<u16>)> = match &router_config.mode {
                    RoutingMode::Regular { worker_urls } => worker_urls
                        .iter()
                        .map(|url| (url.clone(), "regular", None))
                        .collect(),
                    RoutingMode::PrefillDecode {
                        prefill_urls,
                        decode_urls,
                        ..
                    } => {
                        let prefill_workers = prefill_urls
                            .iter()
                            .map(|(url, port)| (url.clone(), "prefill", *port));

                        let decode_workers =
                            decode_urls.iter().map(|url| (url.clone(), "decode", None));

                        prefill_workers.chain(decode_workers).collect()
                    }
                    RoutingMode::EncodePrefillDecode {
                        encode_urls,
                        prefill_urls,
                        decode_urls,
                        ..
                    } => {
                        let encode_workers = encode_urls
                            .iter()
                            .map(|(url, port)| (url.clone(), "encode", *port));
                        let prefill_workers = prefill_urls
                            .iter()
                            .map(|(url, port)| (url.clone(), "prefill", *port));
                        let decode_workers =
                            decode_urls.iter().map(|url| (url.clone(), "decode", None));

                        encode_workers
                            .chain(prefill_workers)
                            .chain(decode_workers)
                            .collect()
                    }
                    RoutingMode::OpenAI { worker_urls }
                    | RoutingMode::Anthropic { worker_urls }
                    | RoutingMode::Gemini { worker_urls } => {
                        let provider_name = router_config.mode_type();
                        return submit_external_worker_jobs(
                            worker_urls,
                            provider_name,
                            router_config,
                            context,
                        )
                        .await;
                    }
                };

                debug!(
                    "Creating AddWorker jobs for {} workers from config",
                    workers.len()
                );

                for (url, worker_type, bootstrap_port) in workers {
                    let url = if router_config.is_sglang_epd() {
                        grpc_registration_url(&url)
                    } else {
                        url
                    };
                    let url_for_error = url.clone(); // Clone for error message
                    let proto_worker_type = match worker_type {
                        "prefill" => WorkerType::Prefill,
                        "decode" => WorkerType::Decode,
                        "encode" => WorkerType::Encode,
                        _ => WorkerType::Regular,
                    };
                    let mut spec = WorkerSpec::new(url);
                    spec.worker_type = proto_worker_type;
                    spec.api_key = router_config.worker_key_for(&spec.url);
                    spec.bootstrap_port = bootstrap_port;
                    apply_startup_worker_config(&mut spec, router_config);
                    let config = spec;

                    let job = Job::AddWorker {
                        config: Box::new(config),
                        registration_mode: WorkerRegistrationMode::Upsert,
                        asker: WorkerJobAsker::Startup,
                        expected_pool_tls_digest: None,
                    };

                    if let Some(queue) = context.worker_job_queue.get() {
                        queue.submit(job).await.map_err(|e| {
                            format!(
                                "Failed to submit AddWorker job for {worker_type} worker {}: {e}",
                                Endpoint::redacted_str(&url_for_error)
                            )
                        })?;
                        worker_count += 1;
                    } else {
                        return Err("JobQueue not available".to_string());
                    }
                }

                Ok(format!("Submitted {worker_count} AddWorker jobs"))
            }
            Job::InitializeMcpServers { mcp_config } => {
                let mut server_count = 0;

                debug!(
                    "Creating RegisterMcpServer jobs for {} MCP servers from config",
                    mcp_config.servers.len()
                );

                for server_config in &mcp_config.servers {
                    let mcp_server_request = McpServerConfigRequest {
                        name: server_config.name.clone(),
                        config: server_config.clone(),
                    };

                    let job = Job::RegisterMcpServer {
                        config: Box::new(mcp_server_request),
                    };

                    if let Some(queue) = context.worker_job_queue.get() {
                        queue.submit(job).await.map_err(|e| {
                            format!(
                                "Failed to submit RegisterMcpServer job for '{}': {}",
                                server_config.name, e
                            )
                        })?;
                        server_count += 1;
                    } else {
                        return Err("JobQueue not available".to_string());
                    }
                }

                Ok(format!("Submitted {server_count} RegisterMcpServer jobs"))
            }
            Job::RegisterMcpServer { config } => {
                let engines = workflow_engines(context)?;

                let workflow_data =
                    create_mcp_workflow_data((**config).clone(), Arc::clone(context));

                run_workflow_to_its_end(
                    &engines.mcp,
                    "mcp_registration",
                    "MCP registration",
                    &config.name,
                    workflow_data,
                    mcp_registration_wait(),
                )
                .await
            }
            Job::AddTokenizer { config } => {
                let result = async {
                    let engines = workflow_engines(context)?;

                    let workflow_data =
                        create_tokenizer_workflow_data(*config.clone(), Arc::clone(context));

                    run_workflow_to_its_end(
                        &engines.tokenizer,
                        "tokenizer_registration",
                        "tokenizer registration",
                        &config.id,
                        workflow_data,
                        tokenizer_registration_wait(),
                    )
                    .await
                }
                .await;
                finish_tokenizer_load(context, &config.name, &config.id, &result).await;
                result
            }
            Job::RemoveTokenizer { request } => {
                if let Some(entry) = context.tokenizer_registry.remove_by_id(&request.id) {
                    context.multimodal_config_registry.remove(&entry.id);
                    context.worker_loaded_tokenizers.remove(&entry.id);
                    note_tokenizer_removed(
                        &context.tokenizer_load_failures,
                        &context.worker_registry,
                        &entry.name,
                    );
                    info!(
                        "Successfully removed tokenizer '{}' (id: {})",
                        entry.name, entry.id
                    );
                    Ok(format!("Tokenizer '{}' removed successfully", entry.name))
                } else {
                    Err(format!("Tokenizer with id '{}' not found", request.id))
                }
            }
        }
    }
}

fn apply_startup_worker_config(spec: &mut WorkerSpec, router_config: &RouterConfig) {
    if let Some(runtime) = router_config.startup_worker_runtime_type {
        spec.runtime_type = runtime;
    }
    spec.max_connection_attempts = router_config
        .connection_attempt_budget(RouterConfig::CONFIGURED_WORKER_ATTEMPTS_PER_SUCCESS);
}

async fn submit_external_worker_jobs(
    worker_urls: &[String],
    provider_name: &str,
    router_config: &RouterConfig,
    context: &Arc<AppContext>,
) -> Result<String, String> {
    let api_key = router_config.api_key.clone();
    let mut submitted_count = 0;

    for url in worker_urls {
        let url_for_error = url.clone();
        let config = build_external_worker_config(url, api_key.clone(), router_config);

        let job = Job::AddWorker {
            config: Box::new(config),
            registration_mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Startup,
            expected_pool_tls_digest: None,
        };

        if let Some(queue) = context.worker_job_queue.get() {
            queue.submit(job).await.map_err(|e| {
                format!(
                    "Failed to submit AddWorker job for {provider_name} endpoint {}: {e}",
                    Endpoint::redacted_str(&url_for_error)
                )
            })?;
            submitted_count += 1;
        } else {
            return Err("JobQueue not available".to_string());
        }
    }

    if submitted_count == 0 {
        info!("{provider_name} mode: no worker URLs provided");
        return Ok(format!(
            "{provider_name} mode: no worker URLs to initialize"
        ));
    }

    Ok(format!(
        "Submitted {submitted_count} AddWorker jobs for {provider_name} endpoints"
    ))
}

fn build_external_worker_config(
    url: &str,
    api_key: Option<String>,
    router_config: &RouterConfig,
) -> WorkerSpec {
    let mut spec = WorkerSpec::new(url);
    spec.runtime_type = RuntimeType::External;
    spec.api_key = api_key;
    // Health config is resolved at worker build time from router
    // defaults + per-worker overrides (spec.health). No need to
    // set spec.health here since these workers have no overrides.
    spec.max_connection_attempts = router_config
        .connection_attempt_budget(RouterConfig::CONFIGURED_WORKER_ATTEMPTS_PER_SUCCESS);
    spec
}

#[cfg(test)]
pub(crate) fn recording_for_tests(
    context: &Arc<AppContext>,
) -> (Arc<JobQueue>, impl FnMut() -> Job) {
    use queue::testing::QueueTest;

    let (queue, mut next_job) = QueueTest::recording(context);
    (queue, move || next_job().expect("a queued job"))
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/job_queue/tests.rs"]
mod tests;
