//! The job queue of a controller's own discovery.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use smg_service_discovery::DISCOVERY_ID_LABEL;
use smg_worker::{
    connection::{engine::EngineConnector, http_client::WorkerHttpClientCache},
    health::overload::OverloadThresholds,
    identity::{basic::RuntimeType, endpoint::Endpoint},
    jobs::{
        queue::{JobHost, JobQueue, JobQueueConfig, JobRun, QueueJob},
        WorkerJob, WorkerJobAsker, WorkerJobs,
    },
    registry::WorkerRegistry,
    settings::{
        RegistrationSettings, RetryConfig, UnhealthyRemovalScope, DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
    },
    worker::{ConnectionMode, EngineDial, HealthCheckConfig, WorkerSpec},
    workflow::{
        connect_grpc_for_probe, discover_engine_labels_guarded, find_workers_by_url, require_host,
        RegistrationGates, WorkerKind, WorkerRegistrationWorkflowData, WorkerRemovalRequest,
        WorkerRemovalWorkflowData, WorkflowHost, DISCOVER_DP_STEP, WORKER_REGISTRATION_WORKFLOW,
        WORKER_REMOVAL_WORKFLOW,
    },
};
use wfaas::{
    BackoffStrategy, FailureAction, RetryPolicy, StepDefinition, StepExecutor, StepId, StepResult,
    ValidationError, WorkflowContext, WorkflowDefinition, WorkflowEngine, WorkflowError,
    WorkflowId, WorkflowResult,
};

use super::{
    super::worker_objects::{http_clients, REQUEST_TIMEOUT_SECS},
    flags::{ClientTls, StartTiming},
    host::Owed,
};
use crate::{
    store::Registrant,
    worker_host::{
        registrant_of, registration_into_store, removal_from_store, Members, MembershipWriter,
        Objects, DISCOVERY,
    },
};

const MARGIN: Duration = Duration::from_secs(30);
const ENDED_RUN_KEPT: Duration = Duration::from_secs(300);
const ENDED_RUN_SWEEP: Duration = Duration::from_secs(60);

const CONFIRM_ENGINE_READ_STEP: &str = "confirm_engine_read";
const ROW_KEPT: &str = "the standing row is kept";
const NO_ROW: &str = "no row is written";
const CONFIRM_ENGINE_READ_TIMEOUT: Duration = Duration::from_secs(10);
/// A second under the step's timeout, so a read that hangs ends the run in the step's own sentence,
/// not in the line's word of a step that timed out.
const CONFIRM_ENGINE_READ_BOUND: Duration = Duration::from_secs(9);
const UNREAD: &str = "the engine's cards were not read";

type Registration = WorkerRegistrationWorkflowData<Jobs>;
type Removal = WorkerRemovalWorkflowData<Jobs>;

#[derive(Clone, Debug, Default)]
pub(crate) struct Notes {
    behind_a_return: bool,
}

/// The line's own read is lenient, and a failed call leaves a gap that would be written as facts
/// the engine dropped; a strict read that fails or differs ends the run with nothing written.
struct ConfirmEngineRead;

#[async_trait]
impl StepExecutor<Registration> for ConfirmEngineRead {
    async fn execute(
        &self,
        context: &mut WorkflowContext<Registration>,
    ) -> WorkflowResult<StepResult> {
        let data = &context.data;
        let host = require_host(data.host.as_ref())?;
        let url = &data.config.url;
        let mode = match data.connection_mode {
            Some(mode @ (ConnectionMode::Http | ConnectionMode::Grpc)) => mode,
            Some(ConnectionMode::Zmq) | None => return Ok(StepResult::Skip),
        };
        let key = data.config.api_key.as_deref();
        if mode.requires_local_grpc_key(key) {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new(CONFIRM_ENGINE_READ_STEP),
                message: "a following gateway has no copy of the gRPC worker key. \
                          Register this worker on a standalone gateway"
                    .to_owned(),
            });
        }
        let behind = data.host_notes.behind_a_return && host.found_here(url);
        if !(behind || data.discovered_labels.is_empty()) {
            return Ok(StepResult::Skip);
        }
        let begins = if host.stands_at(url) {
            ROW_KEPT
        } else {
            NO_ROW
        };
        let kept = |why: String| WorkflowError::StepFailed {
            step_id: StepId::new(CONFIRM_ENGINE_READ_STEP),
            message: format!("{begins}: {why}"),
        };
        let detected = data.detected_runtime_type.clone();
        let runtime = detected.unwrap_or_else(|| data.config.runtime_type.to_string());
        let (client, request_base_url, policy_guard) =
            data.http_target_with_guard(CONFIRM_ENGINE_READ_STEP)?;
        let request_url = if mode == ConnectionMode::Http {
            request_base_url.as_deref().unwrap_or(url.as_str())
        } else {
            url.as_str()
        };
        let connector = host.engine_connector();
        let read = discover_engine_labels_guarded(
            &client,
            connector.as_ref(),
            request_url,
            mode,
            &runtime,
            key,
            true,
            policy_guard.as_ref(),
        );
        let confirmed = async {
            match read.await {
                Ok((strict, _)) => Ok(Some(strict)),
                Err(error) => {
                    let absent = !behind
                        && mode == ConnectionMode::Grpc
                        && implements_no_model_info(
                            connector.as_ref(),
                            url,
                            &runtime,
                            &EngineDial::for_key(key).with_policy_guard(policy_guard.clone()),
                        )
                        .await;
                    if absent {
                        Ok(None)
                    } else {
                        Err(error)
                    }
                }
            }
        };
        let strict = match tokio::time::timeout(CONFIRM_ENGINE_READ_BOUND, confirmed).await {
            Ok(Ok(Some(strict))) => strict,
            Ok(Ok(None)) => return Ok(StepResult::Success),
            Ok(Err(error)) => return Err(kept(format!("{UNREAD}: {error}"))),
            Err(_) => {
                let bound = CONFIRM_ENGINE_READ_BOUND.as_secs();
                return Err(kept(format!("{UNREAD}: the read did not end in {bound} s")));
            }
        };
        if strict != data.discovered_labels {
            return Err(kept(
                "the registration's read of the engine differs from the strict read".to_owned(),
            ));
        }
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, error: &WorkflowError) -> bool {
        matches!(
            error,
            WorkflowError::StepFailed { message, .. } if message.contains(UNREAD)
        )
    }
}

/// Only an explicit `Unimplemented` excuses the failed read. The strict reader erases the status.
async fn implements_no_model_info(
    connector: &dyn EngineConnector,
    url: &str,
    runtime: &str,
    dial: &EngineDial,
) -> bool {
    let Ok(runtime) = runtime.parse::<RuntimeType>() else {
        return false;
    };
    let Ok(engine) = connect_grpc_for_probe(connector, url, runtime, dial).await else {
        return false;
    };
    let answer = engine.model_labels().await;
    matches!(answer, Err(status) if status.code() == tonic::Code::Unimplemented)
}

fn settings(overload: OverloadThresholds, timing: StartTiming) -> RegistrationSettings {
    let health = HealthCheckConfig::default();
    RegistrationSettings {
        dp_awareness: Default::default(),
        upstream_http2: true,
        health_check_timeout_secs: health.timeout_secs,
        startup_timeout_secs: timing.timeout_secs,
        startup_delay_secs: timing.delay_secs,
        startup_check_interval_secs: timing.check_interval_secs,
        model_path: None,
        model_aliases: HashMap::new(),
        // The controller sends a worker no request of a client: the object a
        // registration builds states its row and is dropped.
        retry: RetryConfig::default(),
        retries_enabled: false,
        circuit_breaker: Default::default(),
        circuit_breaker_enabled: false,
        overload_defaults: Some(overload),
        health,
        health_endpoint: "/health".to_owned(),
        zmq_startup_timeout_secs: DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
        request_timeout_secs: REQUEST_TIMEOUT_SECS,
    }
}

/// Disable idle reuse so HTTP/2 negotiation dials fresh connections instead of winning on a pooled
/// HTTP/2 stream.
fn probed(mut spec: WorkerSpec) -> WorkerSpec {
    spec.http_pool.pool_max_idle_per_host = Some(0);
    spec
}

pub(super) fn clients(dial: &ClientTls) -> WorkerHttpClientCache {
    http_clients(
        dial.identity().map(<[u8]>::to_vec),
        dial.ca_certificates().to_vec(),
    )
}

pub(crate) struct Jobs {
    registry: Arc<WorkerRegistry<Members>>,
    clients: Arc<WorkerHttpClientCache>,
    settings: RegistrationSettings,
    registration: WorkflowEngine<Registration>,
    removal: WorkflowEngine<Removal>,
    /// The run's own bound: a job that gave up earlier would free the address while its run went on
    /// to take the worker out.
    removal_wait: Duration,
    objects: Arc<Objects<Members>>,
    owed: Arc<Owed>,
}

impl Jobs {
    pub(crate) fn new(
        objects: &Arc<Objects<Members>>,
        door: Arc<dyn MembershipWriter>,
        overload: OverloadThresholds,
        timing: StartTiming,
        dial: &ClientTls,
        owed: Arc<Owed>,
    ) -> Result<Arc<Self>, ValidationError> {
        Self::swept(objects, door, overload, timing, dial, owed, ENDED_RUN_KEPT)
    }

    /// A job's wait can end ahead of its run, so each engine sweeps its ended runs' states. Call in
    /// a runtime: the sweeps are tasks of it.
    fn swept(
        objects: &Arc<Objects<Members>>,
        door: Arc<dyn MembershipWriter>,
        overload: OverloadThresholds,
        timing: StartTiming,
        dial: &ClientTls,
        owed: Arc<Owed>,
        kept: Duration,
    ) -> Result<Arc<Self>, ValidationError> {
        let settings = settings(overload, timing);
        let registration = WorkflowEngine::new();
        let line = Self::registration_line(&settings, Arc::clone(&door), objects);
        registration.register_workflow(line)?;
        registration.start_cleanup_task(Some(kept), Some(ENDED_RUN_SWEEP));
        let scope = UnhealthyRemovalScope::Disabled;
        let leave = removal_from_store::<Self>(door, Arc::clone(objects), scope);
        let removal_wait = leave
            .steps
            .iter()
            .map(|step| leave.get_timeout(step) * leave.get_retry_policy(step).max_attempts.max(1))
            .sum::<Duration>()
            + MARGIN;
        let removal = WorkflowEngine::new();
        removal.register_workflow(leave)?;
        removal.start_cleanup_task(Some(kept), Some(ENDED_RUN_SWEEP));
        let held = objects.registration_clients(!dial.is_empty(), || clients(dial));
        Ok(Arc::new(Self {
            registry: Arc::clone(objects.registry()),
            clients: held,
            settings,
            registration,
            removal,
            removal_wait,
            objects: Arc::clone(objects),
            owed,
        }))
    }

    fn registration_line(
        settings: &RegistrationSettings,
        door: Arc<dyn MembershipWriter>,
        objects: &Arc<Objects<Members>>,
    ) -> WorkflowDefinition<Registration> {
        let gates = RegistrationGates {
            creation: Some(CONFIRM_ENGINE_READ_STEP),
            ..RegistrationGates::default()
        };
        let confirm = StepDefinition::new(
            CONFIRM_ENGINE_READ_STEP,
            "Confirm the engine's read",
            Arc::new(ConfirmEngineRead),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::from_secs(1)),
        })
        .with_timeout(CONFIRM_ENGINE_READ_TIMEOUT)
        .with_failure_action(FailureAction::FailWorkflow)
        .depends_on(&[DISCOVER_DP_STEP]);
        registration_into_store::<Self>(settings, gates, door, Arc::clone(objects), &[])
            .add_step(confirm)
    }

    /// The queue holds its host weakly: whoever keeps the queue keeps the host beside it.
    pub(crate) fn queue(self: &Arc<Self>) -> Arc<dyn WorkerJobs> {
        JobQueue::new(JobQueueConfig::default(), Arc::downgrade(self))
    }

    fn held_by_another(&self, url: &str, asker: &WorkerJobAsker) -> Option<String> {
        let maker = registrant_of(asker, url).ok()?;
        find_workers_by_url(&self.registry, url)
            .iter()
            .find_map(|standing| {
                let object = self.registry.get_id_by_url(standing.url())?;
                let row = self.objects.row_of(&object)?;
                let refusal = row.made_by(&maker).err()?.to_string();
                Some(refusal)
            })
    }

    fn stands_at(&self, url: &str) -> bool {
        !find_workers_by_url(&self.registry, url).is_empty()
    }

    fn found_here_ids(&self, url: &str) -> impl Iterator<Item = Option<String>> + '_ {
        find_workers_by_url(&self.registry, url)
            .into_iter()
            .filter_map(|w| self.objects.row_of(&self.registry.get_id_by_url(w.url())?))
            .filter(|r| matches!(&r.maker, Registrant::Provider(b) if b.provider() == DISCOVERY))
            .map(|r| r.facts.labels.get(DISCOVERY_ID_LABEL).cloned())
    }

    fn found_here(&self, url: &str) -> bool {
        self.found_here_matches(url, None).is_some()
    }

    fn found_here_matches(&self, url: &str, id: Option<&str>) -> Option<bool> {
        let mut ids = self.found_here_ids(url).peekable();
        ids.peek()?;
        Some(ids.all(|found| found.as_deref() == id))
    }

    fn registration_wait(&self) -> Duration {
        let start = self
            .settings
            .startup_timeout_secs
            .saturating_add(self.settings.startup_delay_secs);
        Duration::from_secs(start).saturating_add(MARGIN)
    }
}

impl WorkflowHost for Jobs {
    type Generation = Members;
    type RegistrationNotes = Notes;

    fn worker_registry(&self) -> &Arc<WorkerRegistry<Members>> {
        &self.registry
    }

    fn worker_client_cache(&self) -> &WorkerHttpClientCache {
        &self.clients
    }

    fn registration_settings(&self) -> &RegistrationSettings {
        &self.settings
    }

    fn requires_http1_on_clear_text(&self) -> bool {
        true
    }

    fn engine_connector(&self) -> Arc<dyn EngineConnector> {
        self.objects.registration_connector()
    }
}

#[async_trait]
impl JobHost for Jobs {
    type Job = WorkerJob;
    const NAME: &'static str = "controller discovery";

    async fn execute(self: &Arc<Self>, job: &WorkerJob, _: &JobRun<'_>) -> Result<String, String> {
        match job {
            WorkerJob::Add {
                spec, mode, asker, ..
            } => {
                // Re-armed below only if a timeout cancels this recovery run before it writes.
                let behind_a_return = self.owed.answer(&spec.url);
                if let Some(why) = self.held_by_another(&spec.url, asker) {
                    return Err(format!("the registration ended ahead of its dial: {why}"));
                }
                let discovery_id = spec.labels.get(DISCOVERY_ID_LABEL).map(String::as_str);
                if behind_a_return
                    && self.found_here_matches(&spec.url, discovery_id) == Some(false)
                {
                    let why = "another discovered instance stands at the address";
                    return Err(format!("the registration ended ahead of its dial: {why}"));
                }
                let mut data = Registration::new(
                    probed((**spec).clone()),
                    mode.clone(),
                    Arc::clone(self),
                    asker.clone(),
                );
                data.worker_kind = Some(WorkerKind::Local);
                data.host_notes = Notes { behind_a_return };
                let run = self
                    .registration
                    .start_workflow(WorkflowId::new(WORKER_REGISTRATION_WORKFLOW), data)
                    .await
                    .map_err(|error| format!("the registration did not start: {error:?}"))?;
                let label = Endpoint::redacted_str(&spec.url);
                let (eng, wait) = (&self.registration, self.registration_wait());
                let state = match eng.wait_for_terminal_state(run, &label, wait).await {
                    Ok(state) => state,
                    Err(timeout) => match eng.cancel_workflow_if_active(run).await {
                        Ok(true) => {
                            let ended = eng.wait_for_terminal_state(run, &label, wait).await;
                            let wrote = matches!(&ended, Ok(s) if s.context.data.workers.is_some());
                            if behind_a_return
                                && !wrote
                                && self.found_here_matches(&spec.url, discovery_id) == Some(true)
                            {
                                self.owed.owe(&spec.url, discovery_id);
                            }
                            return Err(match ended {
                                Ok(_) => format!("{timeout}; its run was cancelled"),
                                Err(err) => format!("{timeout}; cancelled run did not end: {err}"),
                            });
                        }
                        Ok(false) => eng.wait_for_terminal_state(run, &label, wait).await?,
                        Err(_) => return Err(timeout),
                    },
                };
                wfaas::completion_outcome(&state, &label)
            }
            WorkerJob::Remove {
                url,
                expected_revisions,
                asker,
            } => {
                let data = Removal {
                    config: WorkerRemovalRequest {
                        url: url.clone(),
                        expected_revisions: expected_revisions.clone(),
                        exact_http_registration: None,
                    },
                    asker: asker.clone(),
                    workers_to_remove: None,
                    worker_urls: Vec::new(),
                    affected_models: HashSet::new(),
                    host: Some(Arc::clone(self)),
                    actual_workers_to_remove: None,
                    drained_workers: Vec::new(),
                    removed_workers: Vec::new(),
                };
                let run = self
                    .removal
                    .start_workflow(WorkflowId::new(WORKER_REMOVAL_WORKFLOW), data)
                    .await
                    .map_err(|error| format!("the removal did not start: {error:?}"))?;
                let label = Endpoint::redacted_str(url);
                self.removal
                    .wait_for_completion(run, &label, self.removal_wait)
                    .await
                    .inspect(|_| self.owed.retain_standing_for(&self.objects, url))
            }
            WorkerJob::RefreshLabels { url, .. } => {
                let mut ids = self.found_here_ids(url);
                let owed = ids.next().is_some_and(|first| {
                    let id = ids.all(|id| id == first).then_some(first).flatten();
                    self.owed.owe(url, id.as_deref())
                });
                if owed {
                    Ok("the worker's source registers it again at its next pass".to_owned())
                } else {
                    Ok("no row of this replica's discovery stands at the address".to_owned())
                }
            }
            WorkerJob::Update { .. } => Err(format!(
                "a controller's queue runs no {} job",
                job.job_type()
            )),
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/jobs/tests.rs"]
mod tests;
