use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use async_trait::async_trait;
use parking_lot::Mutex;
use smg_worker::{
    connection::{backend_tls::PoolTlsPolicyGuard, http_client::STALE_POOL_TLS_POLICY},
    health::bootstrap_probe,
    identity::basic::{is_tls_policy_current, BasicWorker, Worker},
    jobs::WorkerJobAsker,
    labels::shadow_set,
    registry::WorkerId,
    workflow::WorkerRemovalRequest,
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
        require_app_context, RegisteredIds, WorkerRegistrationData, WorkerRegistrationMode,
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
/// may not record as succeeded. Recorded `Api` ids pin `None`; other `CreateOnly` runs pin
/// `generation_pin`, and runs without recorded ids fall back to pointer matches at their revision.
pub fn registered_entries<D: WorkerRegistrationData>(
    registry: &WorkerRegistry,
    state: &WorkflowState<D>,
) -> HashMap<String, Option<u64>> {
    if let Some(ids) = state.context.data.registered_ids() {
        let ids = ids.lock();
        if !ids.is_empty() {
            let is_api = state.context.data.asker() == WorkerJobAsker::Api;
            return ids
                .iter()
                .filter_map(|(id, generation)| {
                    registry.get(id)?;
                    if is_api {
                        Some((id.as_str().to_string(), None))
                    } else {
                        (registry.registration_generation(id) == Some(*generation))
                            .then(|| (WorkerRemovalRequest::generation_pin(id), Some(*generation)))
                    }
                })
                .collect();
        }
    }
    state
        .context
        .data
        .get_actual_workers()
        .into_iter()
        .flatten()
        .filter_map(|worker| {
            let id = registry.get_id_by_url(worker.url())?;
            let entry = registry.get(&id)?;
            Arc::ptr_eq(&entry, worker).then(|| (id.as_str().to_string(), Some(entry.revision())))
        })
        .collect()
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
        WorkerRegistrationMode::Upsert => {
            let mut live = workers.iter().filter(|w| shadow_set(w.as_ref()).is_none());
            match live.find(|worker| registry.has_shadow_at(worker.base_url())) {
                None => Ok(()),
                Some(worker) => Err(step_failed(format!(
                    "A shadow worker has the address of worker {}, which would serve clients: \
                     remove it first",
                    worker.redacted_url()
                ))),
            }
        }
        WorkerRegistrationMode::ReplaceById { worker_id, .. } if workers.len() != 1 => {
            Err(step_failed(format!(
                "Replacing worker {worker_id} needs exactly one worker, got {}",
                workers.len()
            )))
        }
        WorkerRegistrationMode::ReplaceById { .. } => Ok(()),
    }
}

fn register_worker(
    registry: &WorkerRegistry,
    worker: Arc<dyn Worker>,
    registration_mode: &WorkerRegistrationMode,
) -> WorkflowResult<(WorkerId, Option<u64>)> {
    match registration_mode {
        WorkerRegistrationMode::CreateOnly => registry
            .register_with_generation(worker.clone())
            .map(|(id, generation)| (id, Some(generation)))
            .ok_or_else(|| step_failed(format!("Worker {} already exists", worker.redacted_url()))),
        WorkerRegistrationMode::Upsert => {
            Ok((registry.register_or_replace_clearing_drain(worker), None))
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
                Ok((worker_id, None))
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

/// Two jobs can hold one address, each under its own spelling. So no batch writes between
/// another's check and its writes, nor between the two halves of [`let_go_unserved`].
static WRITES: Mutex<()> = Mutex::new(());

/// Makes one write to the registry, and never between a batch's check and its writes.
pub(crate) fn between_batches<T>(write: impl FnOnce() -> T) -> T {
    let _writes = WRITES.lock();
    write()
}

/// Lets go of the policy of each of `models` that no worker of this node serves.
pub(crate) fn let_go_unserved(app_context: &AppContext, models: impl IntoIterator<Item = String>) {
    let _writes = WRITES.lock();
    for model_id in models {
        if !app_context.worker_registry.serves_model_locally(&model_id) {
            app_context.policy_registry.on_model_unserved(&model_id);
        }
    }
}

fn write_batch(
    app_context: &AppContext,
    workers: &[Arc<dyn Worker>],
    registration_mode: &WorkerRegistrationMode,
    expected_pool_tls_digest: Option<[u8; 32]>,
    symphony_table: Option<&'static str>,
    registered_ids: Option<&RegisteredIds>,
    notify_admission: Option<u64>,
) -> WorkflowResult<()> {
    let _writes = WRITES.lock();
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
            let (worker_id, generation) =
                register_worker(registry, Arc::clone(worker), registration_mode)?;
            if let (Some(ids), Some(generation)) = (registered_ids, generation) {
                ids.lock().push((worker_id.clone(), generation));
            }
            if let (Some(admission), Some(engines)) =
                (notify_admission, app_context.workflow_engines.get())
            {
                engines.note_acquired(&worker_id, admission);
            }
            #[cfg(test)]
            registration_hold::after_register(worker.url());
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
    Ok(())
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

        let record_ids = matches!(registration_mode, WorkerRegistrationMode::CreateOnly);
        let notify_admission = (!matches!(
            registration_mode,
            WorkerRegistrationMode::ReplaceById { .. }
        ))
        .then(|| context.data.registration_admission())
        .flatten();
        write_batch(
            &app_context,
            workers,
            &registration_mode,
            context.data.expected_pool_tls_digest(),
            context.data.symphony_table(),
            record_ids.then(|| context.data.registered_ids()).flatten(),
            notify_admission,
        )?;

        let_go_unserved(&app_context, left_models);

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/shared/register/tests.rs"]
mod tests;
