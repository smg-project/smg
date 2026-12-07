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
use smg_grpc_client::engine_port::GrpcConnector;
use smg_worker::{
    connection::{
        engine::EngineConnector,
        http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
    },
    health::overload::OverloadThresholds,
    identity::endpoint::Endpoint,
    jobs::{
        queue::{JobHost, JobQueue, JobQueueConfig, JobRun, QueueJob},
        WorkerJob, WorkerJobAsker, WorkerJobs,
    },
    registry::WorkerRegistry,
    settings::{
        RegistrationSettings, RetryConfig, UnhealthyRemovalScope, DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
    },
    worker::{ConnectionMode, HealthCheckConfig, WorkerSpec},
    workflow::{
        find_workers_by_url, RegistrationGates, WorkerKind, WorkerRegistrationWorkflowData,
        WorkerRemovalRequest, WorkerRemovalWorkflowData, WorkflowHost,
        WORKER_REGISTRATION_WORKFLOW, WORKER_REMOVAL_WORKFLOW,
    },
};
use wfaas::{ValidationError, WorkflowDefinition, WorkflowEngine, WorkflowId};

use super::flags::{ClientTls, StartTiming};
use crate::worker_host::{
    registrant_of, registration_into_store, removal_from_store, Members, MembershipWriter, Objects,
};

/// The timeout of a request a registration sends its worker, in seconds.
const REQUEST_TIMEOUT_SECS: u64 = 30;
/// What a job's wait adds to its run's own bound.
const MARGIN: Duration = Duration::from_secs(30);
/// How long the state of an ended run is kept where its job's wait ended
/// first: a gateway's value.
const ENDED_RUN_KEPT: Duration = Duration::from_secs(300);
/// The pause between two sweeps of such states: a gateway's value.
const ENDED_RUN_SWEEP: Duration = Duration::from_secs(60);

type Registration = WorkerRegistrationWorkflowData<Jobs>;
type Removal = WorkerRemovalWorkflowData<Jobs>;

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
        overload_defaults: overload,
        health,
        health_endpoint: "/health".to_owned(),
        zmq_startup_timeout_secs: DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
        request_timeout_secs: REQUEST_TIMEOUT_SECS,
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
/// HTTP/1.1.
pub(super) fn clients(dial: &ClientTls) -> WorkerHttpClientCache {
    WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: dial.identity().map(<[u8]>::to_vec),
        ca_certificates: dial.ca_certificates().to_vec(),
        upstream_http2: false,
        request_timeout_secs: REQUEST_TIMEOUT_SECS,
        pool_idle_timeout_secs: 0,
    })
}

/// The host of a controller's job queue: what runs a discovery pass's jobs.
pub(crate) struct Jobs {
    registry: Arc<WorkerRegistry<Members>>,
    clients: WorkerHttpClientCache,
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
}

impl Jobs {
    /// The host of a queue whose jobs write at `door`, over the worker
    /// objects of `objects`, each registration under the start's default
    /// thresholds `overload`, waiting for a starting worker as `timing`
    /// says and dialing its worker with `dial`. A definition that does not
    /// validate is a fault of this file and is answered as it is.
    pub(crate) fn new(
        objects: &Arc<Objects<Members>>,
        door: Arc<dyn MembershipWriter>,
        overload: OverloadThresholds,
        timing: StartTiming,
        dial: &ClientTls,
    ) -> Result<Arc<Self>, ValidationError> {
        Self::swept(objects, door, overload, timing, dial, ENDED_RUN_KEPT)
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
        Ok(Arc::new(Self {
            registry: Arc::clone(objects.registry()),
            clients: clients(dial),
            settings,
            registration,
            removal,
            removal_wait,
            objects: Arc::clone(objects),
        }))
    }

    /// The registration this host runs under `settings`: the worker crate's
    /// line, with the write of the created workers' rows at `door` behind
    /// it. No step of the host stands ahead of the line's first, the dial
    /// that reads how the worker speaks. So that step opens the run, and is
    /// left for the settings' startup delay.
    fn registration_line(
        settings: &RegistrationSettings,
        door: Arc<dyn MembershipWriter>,
        objects: &Arc<Objects<Members>>,
    ) -> WorkflowDefinition<Registration> {
        let gates = RegistrationGates::default();
        registration_into_store::<Self>(settings, gates, door, Arc::clone(objects), &[])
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
    type RegistrationNotes = ();

    fn worker_registry(&self) -> &Arc<WorkerRegistry<Members>> {
        &self.registry
    }

    fn worker_client_cache(&self) -> &WorkerHttpClientCache {
        &self.clients
    }

    fn registration_settings(&self) -> &RegistrationSettings {
        &self.settings
    }

    // The connector each of the replica's worker objects dials through.
    fn engine_connector(&self) -> Arc<dyn EngineConnector> {
        Arc::new(GrpcConnector)
    }
}

#[async_trait]
impl JobHost for Jobs {
    type Job = WorkerJob;
    const NAME: &'static str = "controller discovery";

    async fn execute(self: &Arc<Self>, job: &WorkerJob, _: &JobRun<'_>) -> Result<String, String> {
        match job {
            WorkerJob::Add { spec, mode, asker } => {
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
            // A discovery pass asks neither, and the health loop of a
            // controller is started with no queue.
            WorkerJob::Update { .. } | WorkerJob::RefreshLabels { .. } => Err(format!(
                "a controller's queue runs no {} job",
                job.job_type()
            )),
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/jobs/tests.rs"]
mod tests;
