//! Unified worker registration step.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use async_trait::async_trait;
use smg_worker::{
    connection::{backend_tls::PoolTlsPolicyGuard, http_client::STALE_POOL_TLS_POLICY},
    health::bootstrap_probe,
    identity::basic::{is_tls_policy_current, BasicWorker, Worker},
    registry::WorkerId,
};
use tracing::debug;
use wfaas::{
    StepExecutor, StepId, StepResult, StepStatus, WorkflowContext, WorkflowData, WorkflowError,
    WorkflowResult, WorkflowState,
};

use crate::{
    app_context::AppContext,
    routers::{
        common::{pd_admission, snapshot::WorkerRegistry},
        grpc::regular::symphony::telemetry,
    },
    workflow::data::{require_app_context, WorkerRegistrationData, WorkerRegistrationMode},
};

/// Unified step to register workers in the registry.
///
/// Works with both single workers and batches. Always expects `workers` key
/// in context containing `Vec<Arc<dyn Worker>>`.
/// Works with any workflow data type that implements `WorkerRegistrationData`.
pub struct RegisterWorkersStep;

/// The step's id in the registration DAGs.
pub(crate) const REGISTER_WORKERS_STEP: &str = "register_workers";

/// Whether the registry step of `state` completed: the registration's workers
/// are in the registry, whatever the workflow did after it (a cancellation or
/// a later step's failure leaves them there).
pub fn registered_in<D: WorkflowData>(state: &WorkflowState<D>) -> bool {
    state
        .step_states
        .get(&StepId::new(REGISTER_WORKERS_STEP))
        .is_some_and(|step| step.status == StepStatus::Succeeded)
}

/// The registration's workers that are the registry's entries under their
/// URLs now, by id and revision: what a removal queued for this registration
/// may take. A worker registered or replaced since is not among them, and a
/// registration whose registry step the state does not record as succeeded
/// (a cancellation written while the step ran) is still read from the
/// registry itself.
pub fn registered_entries<D: WorkerRegistrationData>(
    registry: &WorkerRegistry,
    state: &WorkflowState<D>,
) -> HashMap<String, u64> {
    state
        .context
        .data
        .get_actual_workers()
        .into_iter()
        .flatten()
        .filter_map(|worker| {
            let id = registry.get_id_by_url(worker.url())?;
            let entry = registry.get(&id)?;
            Arc::ptr_eq(&entry, worker).then(|| (id.as_str().to_string(), entry.revision()))
        })
        .collect()
}

fn step_failed(message: String) -> WorkflowError {
    WorkflowError::StepFailed {
        step_id: StepId::new(REGISTER_WORKERS_STEP),
        message,
    }
}

/// Reject a batch before any of it is written.
///
/// A data-parallel spec expands to one worker per rank, so a mode that can
/// reject a single worker can also leave earlier ranks registered. Checking
/// the whole batch first keeps that outcome out of the registry.
fn check_batch(
    registry: &WorkerRegistry,
    workers: &[Arc<dyn Worker>],
    registration_mode: &WorkerRegistrationMode,
    expected_pool_tls_digest: Option<[u8; 32]>,
) -> WorkflowResult<()> {
    for worker in workers {
        if !is_tls_policy_current(worker.as_ref()) {
            return Err(step_failed(format!(
                "Worker {} TLS policy changed before registration commit: {STALE_POOL_TLS_POLICY}",
                worker.redacted_url(),
            )));
        }
        if let Some(expected_digest) = expected_pool_tls_digest {
            let guard_digest = worker
                .as_any()
                .downcast_ref::<BasicWorker>()
                .and_then(BasicWorker::http_client_policy_guard)
                .and_then(PoolTlsPolicyGuard::expected_digest);
            if guard_digest != Some(expected_digest) {
                return Err(step_failed(format!(
                    "Worker {} lacks a matching InferencePool BackendTLSPolicy guard before \
                     registration commit",
                    worker.redacted_url(),
                )));
            }
        }
    }
    match registration_mode {
        WorkerRegistrationMode::CreateOnly => {
            let mut batch_urls = HashSet::with_capacity(workers.len());
            for worker in workers {
                if registry.get_by_url(worker.url()).is_some() {
                    return Err(step_failed(format!(
                        "Worker {} already exists",
                        worker.redacted_url()
                    )));
                }
                // The registry is keyed by URL, so a batch that repeats one
                // would register the first and reject the rest.
                if !batch_urls.insert(worker.url()) {
                    return Err(step_failed(format!(
                        "Worker {} appears twice in the same registration",
                        worker.redacted_url()
                    )));
                }
            }
            Ok(())
        }
        // One ID replaces one worker. `PUT` is refused up front for a rank
        // worker. A plain worker whose engine reports several ranks by now
        // is the one other spec that turns into several workers: the
        // creation step refuses its `PUT` first, since the ranks would
        // stand beside the plain worker, and this check stands behind it,
        // before any of them is written.
        WorkerRegistrationMode::ReplaceById { worker_id, .. } if workers.len() != 1 => {
            Err(step_failed(format!(
                "Replacing worker {worker_id} needs exactly one worker, got {}",
                workers.len()
            )))
        }
        _ => Ok(()),
    }
}

fn register_worker(
    registry: &WorkerRegistry,
    worker: Arc<dyn Worker>,
    registration_mode: &WorkerRegistrationMode,
) -> WorkflowResult<WorkerId> {
    match registration_mode {
        WorkerRegistrationMode::CreateOnly => registry
            .register(worker.clone())
            .ok_or_else(|| step_failed(format!("Worker {} already exists", worker.redacted_url()))),
        // A registration of the URL: over a worker its removal drains the
        // new worker starts without that mark, and is admitted as any new
        // worker is.
        WorkerRegistrationMode::Upsert => Ok(registry.register_or_replace_clearing_drain(worker)),
        WorkerRegistrationMode::ReplaceById {
            worker_id,
            expected_revision,
        } => {
            let worker_id = WorkerId::from_string(worker_id.clone());
            let address = worker.redacted_url().to_string();
            // Fails when the ID is gone or the worker moved on, which covers
            // the concurrent DELETE, DELETE + POST, and second-PUT cases, and
            // when a removal is draining the worker.
            if registry.replace_claiming_local_unless_draining(
                &worker_id,
                worker,
                *expected_revision,
            ) {
                Ok(worker_id)
            } else {
                Err(step_failed(format!(
                    "Worker {} at {address} is no longer at revision {expected_revision} or \
                     is being removed, so the replacement was dropped",
                    worker_id.as_str()
                )))
            }
        }
    }
}

/// The models a registration of `workers` may move workers off: every model
/// whose policy a worker it replaces at the same URL keeps
/// ([`WorkerRegistry::policy_model_ids`]). Whether a worker of this node, the
/// replacement included, still serves each one is asked once the
/// registration is written.
fn models_left(registry: &WorkerRegistry, workers: &[Arc<dyn Worker>]) -> HashSet<String> {
    workers
        .iter()
        .filter_map(|worker| registry.get_by_url(worker.url()))
        .flat_map(|replaced| WorkerRegistry::policy_model_ids(&replaced))
        .collect()
}

/// Write a batch to the registry, whole or not at all, and do what follows
/// the write ([`after_write`]).
fn write_batch(
    app_context: &AppContext,
    workers: &[Arc<dyn Worker>],
    registration_mode: &WorkerRegistrationMode,
    expected_pool_tls_digest: Option<[u8; 32]>,
    symphony_table: Option<&'static str>,
) -> WorkflowResult<()> {
    let registry = &app_context.worker_registry;
    check_batch(
        registry,
        workers,
        registration_mode,
        expected_pool_tls_digest,
    )?;

    let mut worker_ids = Vec::with_capacity(workers.len());
    registry.batch_membership(workers.len(), || -> WorkflowResult<()> {
        for worker in workers {
            let worker_id = register_worker(registry, Arc::clone(worker), registration_mode)?;
            debug!(
                "Registered worker {} (model: {}) with ID {:?}",
                worker.redacted_url(),
                worker.model_id(),
                worker_id
            );
            // A decode worker's running window is the PD admission bound; one
            // that reports none leaves the gate off for it, which is said here
            // rather than inferred later from absent series.
            pd_admission::announce_decode_window(worker.as_ref());
            worker_ids.push(worker_id);
        }
        Ok(())
    })?;

    after_write(workers, symphony_table);

    // WorkerMonitor subscribes to registry events directly (see
    // `smg_worker::load::monitor::WorkerMonitor::start_event_loop`), so this
    // step no longer has to push group-add notifications. The
    // monitor's event loop reconciles the impacted groups as soon as the
    // registry emits `WorkerEvent::Registered` or `WorkerEvent::Replaced`.

    // Note: worker_ids are stored for potential future use but not persisted
    // as they are internal registry identifiers
    debug!(
        "Registered {} workers with IDs: {:?}",
        worker_ids.len(),
        worker_ids
    );
    Ok(())
}

/// What a registration does beside the registry's write, once every worker
/// of the batch stands in the registry: the parser series of
/// `symphony_table` and the port probe. The registry's own write moved the
/// pool sizes and settled the retry settings of each model.
fn after_write(workers: &[Arc<dyn Worker>], symphony_table: Option<&'static str>) {
    // Under Symphony the failure classes of the table that reads these
    // workers' model exist at zero from here, once every worker of the
    // batch is in the registry: a registration refused before leaves no
    // series behind. The table was resolved where the model card and the
    // names are (none for an HTTP worker).
    if let Some(table) = symphony_table {
        telemetry::init_table_series(table);
    }

    // The rendezvous port a disaggregated worker advertises is probed once
    // the worker is in the registry (DP ranks share the port), off the
    // registration path: a registration refused before, or a workflow
    // that failed before this step, is never reported as a registered
    // worker with a dead port.
    if let Some(worker) = workers.first() {
        bootstrap_probe::spawn_bootstrap_port_probe(worker.as_ref());
    }
}

/// A test's hold on the registry step, between the engine's cancel read for
/// the step and the step's registry write: the window a `DELETE`'s cancel
/// lands in while the step runs, whose worker the job's end then reads from
/// the registry. Placed by URL for its next registration, taken once.
#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/shared/register/registration_hold.rs"]
pub(crate) mod registration_hold;

#[async_trait]
impl<D: WorkerRegistrationData + WorkflowData> StepExecutor<D> for RegisterWorkersStep {
    async fn execute(&self, context: &mut WorkflowContext<D>) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.get_app_context())?.clone();

        let workers = context
            .data
            .get_actual_workers()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_string()))?;

        // A test's hold on this step's window (`registration_hold`).
        #[cfg(test)]
        {
            if let Some(worker) = workers.first() {
                registration_hold::honour(worker.url()).await;
            }
        }

        let registration_mode = context.data.registration_mode();

        // Read before the registry is written: only the registry as it is
        // now knows the workers this registration replaces.
        let left_models = models_left(&app_context.worker_registry, workers);

        write_batch(
            &app_context,
            workers,
            &registration_mode,
            context.data.expected_pool_tls_digest(),
            context.data.symphony_table(),
        )?;

        // A replacement that moved a worker to another model, or that lists
        // a model fewer, takes the policy of each model no worker of this
        // node serves any more, as the worker's removal would.
        for model_id in &left_models {
            if !app_context.worker_registry.serves_model_locally(model_id) {
                app_context.policy_registry.on_model_unserved(model_id);
            }
        }

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/shared/register/tests.rs"]
mod tests;
