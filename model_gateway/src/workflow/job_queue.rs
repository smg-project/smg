use std::{
    collections::{HashMap, HashSet},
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
        queue::{self, JobHost, JobRun, QueueJob},
        WorkerJob, WorkerJobAsker,
    },
    registry::WorkerId,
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
        registered_entries, registered_in, standing_ids, worker_events::finish_tokenizer_load,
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
        /// The worker a `PATCH` names: the job's status shows to it alone.
        worker_id: Option<String>,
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
            Job::RemoveWorker { .. } => WorkerJob::REMOVAL_TYPE,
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
            Job::RemoveWorker { url, .. } => url,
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
        matches!(self, Self::RemoveWorker { .. })
    }

    fn merge_removals(held: Self, newer: Self) -> Result<Self, (Self, Self)> {
        let jobs = (held, newer);
        let (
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
        ) = jobs
        else {
            return Err(jobs);
        };

        WorkerJob::merge_removals(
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
        .map_err(|(held, newer)| (held.into(), newer.into()))
    }

    fn asker(&self) -> Option<&WorkerJobAsker> {
        match self {
            Job::AddWorker { asker, .. }
            | Job::UpdateWorker { asker, .. }
            | Job::RefreshWorkerLabels { asker, .. }
            | Job::RemoveWorker { asker, .. } => Some(asker),
            Job::InitializeWorkersFromConfig { .. }
            | Job::InitializeMcpServers { .. }
            | Job::RegisterMcpServer { .. }
            | Job::AddWasmModule { .. }
            | Job::RemoveWasmModule { .. }
            | Job::AddTokenizer { .. }
            | Job::RemoveTokenizer { .. } => None,
        }
    }

    fn target_worker_id(&self) -> Option<&str> {
        match self {
            Self::AddWorker {
                registration_mode: WorkerRegistrationMode::ReplaceById { worker_id, .. },
                ..
            } => Some(worker_id.as_str()),
            Self::UpdateWorker { worker_id, .. } => worker_id.as_deref(),
            _ => None,
        }
    }

    fn registers_fresh_identity(&self) -> bool {
        matches!(
            self,
            Self::AddWorker {
                registration_mode: WorkerRegistrationMode::CreateOnly,
                ..
            }
        )
    }

    fn pinned_worker_ids(&self) -> Option<HashSet<String>> {
        match self {
            Self::RemoveWorker {
                expected_revisions: Some(pins),
                ..
            } => Some(pins.keys().cloned().collect()),
            Self::UpdateWorker {
                worker_id: Some(id),
                ..
            } => Some(HashSet::from([id.clone()])),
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
            WorkerJob::Update { url, update, asker } => Self::UpdateWorker {
                url,
                update,
                asker,
                worker_id: None,
            },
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

/// Returns how many registrations the `DELETE` ended; a mark left for a job that has not saved its
/// state yet counts as one.
pub(crate) async fn cancel_registration(
    queue: &JobQueue,
    worker_url: &str,
    worker_id: &WorkerId,
) -> Result<usize, String> {
    let Some(context) = queue.host() else {
        return Err(format!(
            "Job queue shutting down: {} dropped",
            AppContext::NAME
        ));
    };
    let (cancelled, upsert_running) = cancel_registration_states(&context, worker_url).await?;
    if cancelled > 0 || upsert_running || !add_worker_in_flight(queue, worker_url) {
        return Ok(cancelled);
    }
    // The job may have saved its state since the listing above: a second listing catches that, and
    // the job's own read after its save catches the rest.
    queue.set_cancel_mark(worker_id);
    let (cancelled, upsert_running) = match cancel_registration_states(&context, worker_url).await {
        Ok(found) => found,
        Err(message) => {
            queue.clear_cancel_mark(worker_id);
            return Err(message);
        }
    };
    if cancelled > 0
        || upsert_running
        || !add_worker_in_flight(queue, worker_url)
        || context.worker_registry.get_url_by_id(worker_id).as_deref() != Some(worker_url)
    {
        queue.clear_cancel_mark(worker_id);
        return Ok(cancelled);
    }
    Ok(1)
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

async fn cancel_registration_states(
    context: &AppContext,
    worker_url: &str,
) -> Result<(usize, bool), String> {
    let engine = &workflow_engines(context)?.worker_registration;
    let states = engine
        .state_store()
        .list_all()
        .await
        .map_err(|e| format!("Failed to list registration workflows: {e:?}"))?;
    let mut cancelled = 0;
    let mut upsert_running = false;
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
            upsert_running |= matches!(
                state.context.data.registration_mode,
                WorkerRegistrationMode::Upsert
            ) && matches!(
                state.status,
                WorkflowStatus::Pending | WorkflowStatus::Running
            );
            continue;
        }
        match state.status {
            WorkflowStatus::Pending | WorkflowStatus::Running => {
                match engine.cancel_workflow(state.instance_id).await {
                    Ok(()) => cancelled += 1,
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
            WorkflowStatus::Cancelled => cancelled += 1,
            WorkflowStatus::Paused | WorkflowStatus::Completed | WorkflowStatus::Failed => {}
        }
    }
    Ok((cancelled, upsert_running))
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
    if let Some(claim) = queue.claim_if_idle(&job) {
        return queue
            .submit_claimed(job, claim)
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

#[async_trait]
impl JobHost for AppContext {
    type Job = Job;
    const NAME: &'static str = "AppContext";

    fn mark_id(&self, job: &Job) -> Option<WorkerId> {
        own_mark_id(job, &self.worker_registry)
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

    fn registration_stands(&self, _job: &Job, registered_ids: &[String]) -> bool {
        registered_ids.iter().all(|id| {
            self.worker_registry
                .get_url_by_id(&WorkerId::from_string(id.clone()))
                .is_some()
        })
    }

    async fn execute(self: &Arc<Self>, job: &Job, run: &JobRun<'_>) -> Result<String, String> {
        let context = self;
        match job {
            Job::AddWorker {
                config,
                registration_mode,
                asker,
                expected_pool_tls_digest,
            } => {
                if take_mark(run.cancelled_before_start, run.own_id) {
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
                let instance_id = engines
                    .worker_registration
                    .start_workflow(WorkflowId::new("worker_registration"), workflow_data)
                    .await
                    .map_err(|e| format!("Failed to start worker registration workflow: {e:?}"))?;
                // A DELETE between the read above and the state's save found no state to cancel and
                // left its mark: the workflow just started is cancelled here.
                if take_mark(run.cancelled_before_start, run.own_id) {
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
                let create_only = matches!(registration_mode, WorkerRegistrationMode::CreateOnly);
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
                    Ok(_) => {
                        let ids = standing_ids(&context.worker_registry, &state.context.data);
                        if ids.is_empty()
                            && !state
                                .context
                                .data
                                .host_notes
                                .registered_worker_ids
                                .is_empty()
                        {
                            run.registered_fresh_id.store(false, Ordering::Relaxed);
                        } else {
                            if state.context.data.host_notes.registered_fresh_id {
                                run.registered_fresh_id.store(true, Ordering::Relaxed);
                            }
                            if !ids.is_empty() {
                                let _ = run.registered_worker_ids.set(ids);
                            }
                        }
                        outcome
                    }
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
            Job::UpdateWorker {
                url,
                update,
                asker,
                worker_id,
            } => {
                let engines = workflow_engines(context)?;

                let mut workflow_data = create_worker_update_workflow_data(
                    url.to_string(),
                    (**update).clone(),
                    Arc::clone(context),
                    asker.clone(),
                );
                workflow_data.target_worker_id.clone_from(worker_id);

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
            } => {
                let engines = workflow_engines(context)?;

                let workflow_data = create_worker_removal_workflow_data(
                    url.to_string(),
                    expected_revisions.clone(),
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
