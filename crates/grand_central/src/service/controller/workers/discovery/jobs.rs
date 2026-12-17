//! The job queue of a controller's own discovery.
//!
//! A discovery pass asks its host's queue to register the workers it found
//! and to remove the ones its source lists no more. The queue is the worker
//! crate's ([`JobQueue`]) and [`Jobs`] is its host: it runs each job as that
//! crate's workflow, with the store's write at the replica's own door
//! ([`registration_into_store`], [`removal_from_store`]). A registration
//! dials the worker as a gateway's does, and its last step writes the
//! worker's row. A removal marks the rows draining, waits for the workers to
//! settle and takes the rows out. The replica's worker objects follow the
//! rows: no step here writes the registry.
//!
//! The replica's probe loop asks the queue for a label refresh where a
//! worker comes back into service. The queue owes the address of a row
//! this replica's discovery made ([`Owed`]), and the source's next pass
//! registers the worker again.
//!
//! A step of this host confirms the read of such a registration, and of
//! any other whose read came back with nothing ([`ConfirmEngineRead`]).
//! The line's own read is lenient: a call of it that fails leaves a gap.
//! Over a row in service the gap would be written as facts the engine
//! dropped, and a read that came back with nothing would write the worker
//! under no model of its own. The step reads the engine again in the
//! strict form, and a run whose reads do not agree ends with nothing
//! written.
//!
//! The door reads the term this replica leads under at each write, so a job
//! that ends behind a lost lead writes nothing.
//!
//! The door refuses a registration over a row another maker holds, where
//! its dial reads that row's wire. A job that meets such a row at its
//! address ends ahead of its dial ([`Jobs::held_by_another`]): the worker
//! gets no call of it. An address its source lists with no scheme meets a
//! row under either wire.
//!
//! A job's wait can end ahead of its run. Each engine sweeps the state such
//! a run leaves at its end ([`Jobs::swept`]).

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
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

/// What a job's wait adds to its run's own bound.
const MARGIN: Duration = Duration::from_secs(30);
/// How long the state of an ended run is kept where its job's wait ended
/// first: a gateway's value.
const ENDED_RUN_KEPT: Duration = Duration::from_secs(300);
/// The pause between two sweeps of such states: a gateway's value.
const ENDED_RUN_SWEEP: Duration = Duration::from_secs(60);

/// The step of a controller's registration that confirms what the line
/// read of its engine ([`ConfirmEngineRead`]).
const CONFIRM_ENGINE_READ_STEP: &str = "confirm_engine_read";
/// How the sentence of a run begins that the step ends over a standing
/// row.
const ROW_KEPT: &str = "the standing row is kept";
/// How it begins where no row stands at the address: a worker's first
/// registration.
const NO_ROW: &str = "no row is written";
/// One attempt's timeout of the step.
const CONFIRM_ENGINE_READ_TIMEOUT: Duration = Duration::from_secs(10);
/// How long the step's read of an engine may take: a second under the
/// step's timeout. A call that hangs so ends the run in the step's own
/// sentence, not in the line's word of a step that timed out.
const CONFIRM_ENGINE_READ_BOUND: Duration = Duration::from_secs(9);
/// What that sentence says where the strict read itself failed: the step
/// is tried again there.
const UNREAD: &str = "the engine's cards were not read";

type Registration = WorkerRegistrationWorkflowData<Jobs>;
type Removal = WorkerRemovalWorkflowData<Jobs>;

/// What a controller's registration notes for its own step.
#[derive(Clone, Debug, Default)]
pub(crate) struct Notes {
    /// Whether a pass asked the registration behind its worker's return
    /// into service ([`Owed::answer`]).
    behind_a_return: bool,
}

/// Confirms what a registration read of its engine. The read behind a
/// worker's return into service is confirmed whole: a pass asked it for
/// an owed address, and a row this replica's discovery made stands there
/// ([`Owed::answer`]). Any other registration is confirmed where the
/// line's read came back with nothing: a worker's first one, and the one
/// a source's changed spec asks over a standing row.
///
/// The line's own read is lenient: a call of it that fails leaves a gap.
/// Behind a return the gap would be written as facts the engine dropped:
/// its model's name, its context window, its labels. A read that came
/// back with nothing would write a worker under no model of its own,
/// which no request that names a model reaches. So the step reads the
/// engine again by the worker crate's one reader in its strict form, as a
/// gateway's label refresh reads it. Where that read fails or differs
/// from the line's, the run ends here and nothing is written: no row for
/// a new worker, and a standing row stays as it was. The source's next
/// pass asks a first registration and a changed spec again, and a
/// worker's next return into service asks the read behind a return.
///
/// The read is bounded ([`CONFIRM_ENGINE_READ_BOUND`]): one whose call
/// hangs fails as one whose call fails, in the same sentence.
///
/// An engine that implements no model info has nothing to confirm
/// ([`implements_no_model_info`]): outside a return its registration
/// stands as it was read, as before.
///
/// A read that got some of the engine's facts is not confirmed outside a
/// return: a call of it that failed leaves a gap, as before. An engine on
/// the ZMQ wire reports at its handshake, and no step reads it here.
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
        // The read behind a return is confirmed whole. Any other one is
        // confirmed where it came back with nothing: a call of it failed,
        // or the engine offers none.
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
                    // An engine that implements no model info has nothing
                    // to confirm: outside a return its registration stands
                    // as it was read, as before.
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
        // The read ends under the step's own timeout, so a call that hangs
        // ends the run in the step's sentence too.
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

    /// A strict read that failed is tried again. Two reads that differ end
    /// the run at once.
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

/// What a controller states for every registration it runs. Two things
/// are its start's. One is `overload`, the default overload thresholds.
/// The object a registration builds states them, as the row's standing
/// object does while the document's overload switch is on. That object is
/// dropped, and no row reads them. The other is `timing`: a found worker
/// is left alone for its delay, and is then polled every check interval
/// until its timeout.
/// The rest is fixed here. A worker's row states the worker crate's
/// default health checks where its registration states none.
///
/// A registration finds the HTTP version of a worker whose address states
/// `http://`, as a gateway's does under its HTTP/2 switch: it probes
/// HTTP/2 by prior knowledge beside HTTP/1.1, and the row states what the
/// worker answered. An address that states no scheme is probed over
/// HTTP/1.1 alone ([`probed`]). The controller has no such switch of its
/// own. Each host that follows the row dials by it under its own.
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
        // The controller has no switch that requires TLS to a worker.
        tls_only: false,
    }
}

/// `spec` as a controller's registration probes it. An address that states
/// no scheme is probed for HTTP and for gRPC together, and HTTP takes the
/// worker where its probe is answered. A gRPC server answers the probe of
/// HTTP/2 by prior knowledge with a status of success, so that probe would
/// take a gRPC worker for an HTTP one. Such an address is probed over
/// HTTP/1.1 alone, as it was before a registration found the version: its
/// spec declares that version, and its row states HTTP/1.1 where the worker
/// speaks HTTP. A spec that declares a version keeps its own.
fn probed(mut spec: WorkerSpec) -> WorkerSpec {
    if spec.http_pool.http2.is_none() && ConnectionMode::from_url(&spec.url).is_none() {
        spec.http_pool.http2 = Some(false);
    }
    spec
}

/// The HTTP clients a controller dials a found worker with, at its
/// registration and behind it, with the client identity and the private
/// CAs of `dial` where the start gave any. They are not built for HTTP/2
/// upstreams. A registration whose probe was answered over HTTP/2 keeps
/// the prior-knowledge client, and its own reads of that worker go over
/// it. The object that stands for the worker's row is dialed over
/// HTTP/1.1. Their settings are the replica's ([`http_clients`]).
pub(super) fn clients(dial: &ClientTls) -> WorkerHttpClientCache {
    http_clients(
        dial.identity().map(<[u8]>::to_vec),
        dial.ca_certificates().to_vec(),
    )
}

/// The host of a controller's job queue: what runs a discovery pass's jobs.
pub(crate) struct Jobs {
    registry: Arc<WorkerRegistry<Members>>,
    /// The clients the holder builds a found row's object with, where it
    /// was handed them: a registration's probe and the row's standing
    /// object then hold one client.
    clients: Arc<WorkerHttpClientCache>,
    settings: RegistrationSettings,
    registration: WorkflowEngine<Registration>,
    removal: WorkflowEngine<Removal>,
    /// How long a removal's job waits for its run: the run's own bound. A
    /// job that gave up earlier would free the address while its run went
    /// on to take the worker out.
    removal_wait: Duration,
    /// The holder of the replica's worker objects: a registration reads
    /// there who made the rows that stand at its address, ahead of its
    /// dial ([`Self::held_by_another`]).
    objects: Arc<Objects<Members>>,
    /// The addresses a label refresh owes a registration again: the
    /// discovery's host reads them at a pass.
    owed: Arc<Owed>,
}

impl Jobs {
    /// The host of a queue whose jobs write at `door`, over the worker
    /// objects of `objects`, each registration under the start's default
    /// thresholds `overload`, waiting for a starting worker as `timing`
    /// says and dialing its worker with `dial`. A label refresh owes its
    /// address in `owed`. A definition that does not validate is a fault of
    /// this file and is answered as it is.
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

    /// [`Self::new`] with `kept`, how long an ended run's state stands
    /// ahead of its sweep.
    ///
    /// A job's wait can end ahead of its run: a starting worker is probed
    /// for longer than the wait where each probe runs to its timeout.
    /// Nobody then takes the run's state at its end, and that state holds
    /// this host. So each engine sweeps the states of its ended runs, as a
    /// gateway's engines do. A sweep's task ends with its engine. Called
    /// in a runtime: the sweeps are tasks of it.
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
        // A probe removes no row here, so no removal is the health loop's.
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
        // The clients the holder builds a found row's object with: its
        // found ones where the start gave an identity or a CA, else its
        // own. A holder that was handed none leaves the jobs a cache of
        // `dial`'s.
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

    /// The registration this host runs under `settings`: the worker crate's
    /// line, with the write of the created workers' rows at `door` behind
    /// it. No step of the host stands ahead of the line's first, the dial
    /// that reads how the worker speaks. So that step opens the run, and is
    /// left for the settings' startup delay. One step of the host stands
    /// ahead of the creation: the confirmation of the line's read
    /// ([`ConfirmEngineRead`]), tried as the line's read is.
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

    /// The worker crate's queue over this host. The queue holds its host
    /// weakly: whoever keeps the queue keeps the host beside it.
    pub(crate) fn queue(self: &Arc<Self>) -> Arc<dyn WorkerJobs> {
        JobQueue::new(JobQueueConfig::default(), Arc::downgrade(self))
    }

    /// Why a registration of the worker at `url` ends ahead of its dial: a
    /// row stands at that address, the worker's own or a rank's, that
    /// `asker` did not make. The door refuses the write over such a row
    /// where the dial reads the row's wire. The answer is the store's
    /// sentence of that row. `None` where every row there is the asker's,
    /// and where none stands.
    ///
    /// The rows are read from the replica's worker objects, which follow
    /// the store's rows: the workers the worker crate finds at the address
    /// ([`find_workers_by_url`]). An address with a scheme finds the rows
    /// of that scheme, as a registration's own step finds them behind its
    /// dial. An address with no scheme, as some sources list one, finds
    /// the rows of every scheme. So a row another maker holds under a wire
    /// the worker no longer speaks ends the job too, where the door wrote
    /// such a registration beside that row. A row that left a moment ago
    /// is answered here until its object leaves: the pass behind it asks
    /// again.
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

    /// Whether a worker stands at `url`, its own row or a rank's
    /// ([`find_workers_by_url`]), whoever made it.
    fn stands_at(&self, url: &str) -> bool {
        !find_workers_by_url(&self.registry, url).is_empty()
    }

    /// Whether a row this replica's discovery made stands at `url`, the
    /// worker's own or a rank's ([`find_workers_by_url`]). A row another
    /// maker stated over the membership door is that maker's to state
    /// again.
    fn found_here(&self, url: &str) -> bool {
        find_workers_by_url(&self.registry, url)
            .iter()
            .any(|standing| {
                let object = self.registry.get_id_by_url(standing.url());
                let row = object.and_then(|object| self.objects.row_of(&object));
                row.is_some_and(|row| {
                    matches!(&row.maker, Registrant::Provider(by) if by.provider() == DISCOVERY)
                })
            })
    }

    /// How long a registration's job waits for its run: the worker's whole
    /// start, as a gateway's job waits. The start states the two numbers,
    /// so their sum stops at the most a wait holds.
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

    // The connector each of the replica's worker objects dials through,
    // which its holder was handed: the engine clients' own under a stock
    // bind, and a host's where the bind stated one
    // (`Controller::bind_dialing`). So a registration's reads of a worker
    // and that worker's object dial through one connector. A holder that
    // was handed none leaves the jobs the engine clients' own.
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
                // What a pass asked for the address is answered by this job,
                // however it ends.
                let behind_a_return = self.owed.answer(&spec.url);
                // A row another maker holds stands at the address: the job
                // ends here, with the store's sentence, and its worker gets
                // no call of it. The door refuses the write over such a row
                // where the dial reads the row's wire.
                if let Some(why) = self.held_by_another(&spec.url, asker) {
                    return Err(format!("the registration ended ahead of its dial: {why}"));
                }
                let mut data = Registration::new(
                    probed((**spec).clone()),
                    mode.clone(),
                    Arc::clone(self),
                    asker.clone(),
                );
                // The kind is its host's to state, and every step of the line
                // skips a registration of another kind. A controller's
                // discovery finds the engines its deployment runs.
                data.worker_kind = Some(WorkerKind::Local);
                data.host_notes = Notes { behind_a_return };
                let run = self
                    .registration
                    .start_workflow(WorkflowId::new(WORKER_REGISTRATION_WORKFLOW), data)
                    .await
                    .map_err(|error| format!("the registration did not start: {error:?}"))?;
                let label = Endpoint::redacted_str(&spec.url);
                self.registration
                    .wait_for_completion(run, &label, self.registration_wait())
                    .await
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
            }
            // The probe loop asks it where a worker comes into service:
            // its engine may be another process at the address. The source
            // of a row this replica's discovery made registers the worker
            // again at its next pass ([`Owed`]): the registration's read of
            // the engine's cards and labels, and its write in place. No
            // engine is read here, and a row another maker stated is left
            // as stated.
            WorkerJob::RefreshLabels { url, .. } => {
                if self.found_here(url) && self.owed.owe(url) {
                    Ok("the worker's source registers it again at its next pass".to_owned())
                } else {
                    Ok("no row of this replica's discovery stands at the address".to_owned())
                }
            }
            // No asker of a controller sends an update.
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
