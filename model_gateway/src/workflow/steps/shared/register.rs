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
    workflow::data::{
        require_app_context, WorkerRegistrationData, WorkerRegistrationMode, WorkerWorkflowData,
    },
};

/// Registers workers in the registry, singly or as a batch.
pub struct RegisterWorkersStep;

pub(crate) const REGISTER_WORKERS_STEP: &str = "register_workers";

/// Whether the registry step of `state` completed: the workers are in the registry
/// whatever the workflow did after it (a cancellation or a later failure leaves them there).
pub fn registered_in<D: WorkflowData>(state: &WorkflowState<D>) -> bool {
    state
        .step_states
        .get(&StepId::new(REGISTER_WORKERS_STEP))
        .is_some_and(|step| step.status == StepStatus::Succeeded)
}

/// Read from the registry, not from the step state, which a cancellation written while the step ran
/// may not record as succeeded.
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

/// The ids a finished registration reports to the queue: its workers' ids and the group id that
/// retained ZMQ ranks keep. None once another worker holds one of its URLs: a removal pin the
/// registration does not name may then be a successor's, so it retires none by id.
pub fn standing_ids(registry: &WorkerRegistry, data: &WorkerWorkflowData) -> Vec<String> {
    let workers = data.actual_workers.as_deref().unwrap_or_default();
    let mut ids = data.host_notes.registered_worker_ids.clone();
    let stands = |(worker, id): (&Arc<dyn Worker>, &String)| {
        registry
            .get_id_by_url_or_reservation(worker.url())
            .is_some_and(|held| held.as_str() == id)
    };
    if workers.len() != ids.len() || !workers.iter().zip(&ids).all(stands) {
        return Vec::new();
    }
    for worker in workers {
        let group = worker
            .as_any()
            .downcast_ref::<BasicWorker>()
            .and_then(BasicWorker::zmq_group_id);
        if let Some(group) = group.filter(|group| {
            registry.get_url_by_id(group).as_deref() == Some(worker.base_url())
                && ids.iter().all(|id| id != group.as_str())
        }) {
            ids.push(group.as_str().to_owned());
        }
    }
    ids
}

fn step_failed(message: String) -> WorkflowError {
    WorkflowError::StepFailed {
        step_id: StepId::new(REGISTER_WORKERS_STEP),
        message,
    }
}

/// A data-parallel spec expands to one worker per rank, so a rejection partway through could leave
/// earlier ranks registered.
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
                // The registry is keyed by URL: a repeat would register the first, reject the rest.
                if !batch_urls.insert(worker.url()) {
                    return Err(step_failed(format!(
                        "Worker {} appears twice in the same registration",
                        worker.redacted_url()
                    )));
                }
            }
            Ok(())
        }
        WorkerRegistrationMode::ReplaceById { worker_id, .. } if workers.len() != 1 => {
            Err(step_failed(format!(
                "Replacing worker {worker_id} needs exactly one worker, got {}",
                workers.len()
            )))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
fn register_worker(
    registry: &WorkerRegistry,
    worker: Arc<dyn Worker>,
    registration_mode: &WorkerRegistrationMode,
) -> WorkflowResult<WorkerId> {
    register_worker_with_freshness(registry, worker, registration_mode).map(|(id, _)| id)
}

fn register_worker_with_freshness(
    registry: &WorkerRegistry,
    worker: Arc<dyn Worker>,
    registration_mode: &WorkerRegistrationMode,
) -> WorkflowResult<(WorkerId, bool)> {
    match registration_mode {
        WorkerRegistrationMode::CreateOnly => registry
            .register(worker.clone())
            .map(|id| (id, true))
            .ok_or_else(|| step_failed(format!("Worker {} already exists", worker.redacted_url()))),
        WorkerRegistrationMode::Upsert => {
            Ok(registry.register_or_replace_clearing_drain_with_freshness(worker))
        }
        WorkerRegistrationMode::ReplaceById {
            worker_id,
            expected_revision,
        } => {
            let worker_id = WorkerId::from_string(worker_id.clone());
            let address = worker.redacted_url().to_string();
            if registry.replace_claiming_local_unless_draining(
                &worker_id,
                worker,
                *expected_revision,
            ) {
                Ok((worker_id, false))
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

fn models_left(registry: &WorkerRegistry, workers: &[Arc<dyn Worker>]) -> HashSet<String> {
    workers
        .iter()
        .filter_map(|worker| registry.get_by_url(worker.url()))
        .flat_map(|replaced| WorkerRegistry::policy_model_ids(&replaced))
        .collect()
}

fn write_batch(
    app_context: &AppContext,
    workers: &[Arc<dyn Worker>],
    registration_mode: &WorkerRegistrationMode,
    expected_pool_tls_digest: Option<[u8; 32]>,
    symphony_table: Option<&'static str>,
) -> WorkflowResult<(Vec<WorkerId>, bool)> {
    let registry = &app_context.worker_registry;
    check_batch(
        registry,
        workers,
        registration_mode,
        expected_pool_tls_digest,
    )?;

    let mut worker_ids = Vec::with_capacity(workers.len());
    let mut all_fresh = !workers.is_empty();
    registry.batch_membership(workers.len(), || -> WorkflowResult<()> {
        for worker in workers {
            let (worker_id, fresh) =
                register_worker_with_freshness(registry, Arc::clone(worker), registration_mode)?;
            all_fresh &= fresh;
            debug!(
                "Registered worker {} (model: {}) with ID {:?}",
                worker.redacted_url(),
                worker.model_id(),
                worker_id
            );
            pd_admission::announce_decode_window(registry, worker);
            worker_ids.push(worker_id);
        }
        Ok(())
    })?;

    after_write(workers, symphony_table);

    debug!(
        "Registered {} workers with IDs: {:?}",
        worker_ids.len(),
        worker_ids
    );
    Ok((worker_ids, all_fresh))
}

fn after_write(workers: &[Arc<dyn Worker>], symphony_table: Option<&'static str>) {
    if let Some(table) = symphony_table {
        telemetry::init_table_series(table);
    }

    // The port is probed only once the worker is registered (DP ranks share the port), so a refused
    // registration is never reported with a dead port.
    if let Some(worker) = workers.first() {
        bootstrap_probe::spawn_bootstrap_port_probe(worker.as_ref());
    }
}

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

        #[cfg(test)]
        {
            if let Some(worker) = workers.first() {
                registration_hold::honour(worker.url()).await;
            }
        }

        let registration_mode = context.data.registration_mode();

        // Read before the write: only the registry as it is now knows the replaced workers.
        let left_models = models_left(&app_context.worker_registry, workers);

        let (registered_worker_ids, registered_fresh_id) = write_batch(
            &app_context,
            workers,
            &registration_mode,
            context.data.expected_pool_tls_digest(),
            context.data.symphony_table(),
        )?;
        context.data.set_registered_worker_ids(
            registered_worker_ids
                .into_iter()
                .map(|id| id.as_str().to_string())
                .collect(),
        );
        context.data.set_registered_fresh_id(registered_fresh_id);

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
