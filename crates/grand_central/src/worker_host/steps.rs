//! Registration and removal steps for a host that keeps a membership store.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use smg_worker::{
    identity::{basic::Worker, endpoint::Endpoint},
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    registry::{Generation, WorkerId as ObjectId, WorkerRegistry},
    settings::{RegistrationSettings, UnhealthyRemovalScope},
    workflow::{
        pin, require_host, single_attempt, worker_registration_workflow, worker_removal_workflow,
        Pin, RegistrationGates, RemovalOrder, WorkerKind, WorkerList,
        WorkerRegistrationWorkflowData, WorkerRemovalWorkflowData, WorkflowHost,
        CREATE_LOCAL_WORKER_STEP, FIND_WORKERS_TO_REMOVE_STEP, SETTLE_DRAINED_WORKERS_STEP,
    },
};
use tracing::{debug, warn};
use wfaas::{
    FailureAction, StepDefinition, StepExecutor, StepId, StepResult, WorkflowContext,
    WorkflowDefinition, WorkflowError, WorkflowResult,
};

use super::{
    found::engine_of, MembershipWriteOutcome, MembershipWriteRefused, MembershipWriter, Objects,
    Over, Precondition, Remover, RowRevision, DISCOVERY,
};
use crate::store::{ProviderKeyError, Registrant};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RegistrantError {
    /// Health checks ask for removals.
    #[error("health checks do not register workers")]
    Health,
    #[error(transparent)]
    Unmade(#[from] ProviderKeyError),
}

/// Pass the address as written in the job's spec.
pub fn registrant_of(asker: &WorkerJobAsker, address: &str) -> Result<Registrant, RegistrantError> {
    match asker {
        WorkerJobAsker::Api | WorkerJobAsker::Startup => Ok(Registrant::Control),
        WorkerJobAsker::Discovery => Ok(Registrant::provider(DISCOVERY, address)?),
        WorkerJobAsker::Health => Err(RegistrantError::Health),
    }
}

pub fn remover_of(asker: &WorkerJobAsker, scope: UnhealthyRemovalScope) -> Remover<'static> {
    match asker {
        WorkerJobAsker::Api | WorkerJobAsker::Startup => Remover::Registrant(&Registrant::Control),
        WorkerJobAsker::Discovery => Remover::Provider(DISCOVERY),
        WorkerJobAsker::Health => Remover::Health(scope),
    }
}

pub const WRITE_WORKERS_TO_STORE_STEP: &str = "write_workers_at_door";
pub const DRAIN_WORKERS_IN_STORE_STEP: &str = "drain_workers_at_door";
pub const REMOVE_WORKERS_FROM_STORE_STEP: &str = "remove_workers_at_door";

pub(crate) struct WriteWorkersToStore<G> {
    door: Arc<dyn MembershipWriter>,
    objects: Arc<Objects<G>>,
}

pub(crate) struct DrainWorkersInStore<G> {
    door: Arc<dyn MembershipWriter>,
    objects: Arc<Objects<G>>,
    scope: UnhealthyRemovalScope,
}

pub(crate) struct RemoveWorkersFromStore<G> {
    door: Arc<dyn MembershipWriter>,
    objects: Arc<Objects<G>>,
    scope: UnhealthyRemovalScope,
}

/// Write local workers once all steps in `behind` finish, or after creation if empty.
/// The write must be the sole direct successor of each listed step. Parallel successors
/// can overwrite each other's changes because each writes back the whole run.
/// The host's own steps write other worker kinds. Rows keep no credentials.
///
/// The door writes one engine's ranks in one turn. Upserts impose no precondition.
/// Create-only expects absence. After losing leadership, a retry may add the missing
/// ranks under [`Precondition::Absent`]. Replacement by ID requires a single worker
/// whose URL matches the registry worker at the job's revision and a row for that
/// registry worker in `objects`.
pub fn registration_into_store<H: WorkflowHost>(
    settings: &RegistrationSettings,
    gates: RegistrationGates,
    door: Arc<dyn MembershipWriter>,
    objects: Arc<Objects<H::Generation>>,
    behind: &[&'static str],
) -> WorkflowDefinition<WorkerRegistrationWorkflowData<H>> {
    let dependencies = if behind.is_empty() {
        &[CREATE_LOCAL_WORKER_STEP]
    } else {
        behind
    };
    worker_registration_workflow(settings, gates).add_step(
        StepDefinition::new(
            WRITE_WORKERS_TO_STORE_STEP,
            "Write workers at the membership door",
            Arc::new(WriteWorkersToStore { door, objects }),
        )
        .with_timeout(Duration::from_secs(5))
        .with_failure_action(FailureAction::FailWorkflow)
        .depends_on(dependencies),
    )
}

/// A door writing through the holder drains the object with its row so decisions
/// reading its status stop picking it. After settling, the door drops the object
/// with the row on successful removal. A row-only drain leaves the object's status unchanged.
///
/// As in the registry, each removal write gets one attempt. Later host steps see
/// workers removed or found gone and objects without rows. They skip workers left
/// standing under a changed registration or after a refusal. If the door refuses
/// the asker and the job drained nothing, the drain step fails with the door's reason.
pub fn removal_from_store<H: WorkflowHost>(
    door: Arc<dyn MembershipWriter>,
    objects: Arc<Objects<H::Generation>>,
    scope: UnhealthyRemovalScope,
) -> WorkflowDefinition<WorkerRemovalWorkflowData<H>> {
    worker_removal_workflow(RemovalOrder::Door {
        drain: DRAIN_WORKERS_IN_STORE_STEP,
    })
    .add_step(
        StepDefinition::new(
            DRAIN_WORKERS_IN_STORE_STEP,
            "Drain workers at the membership door",
            Arc::new(DrainWorkersInStore {
                door: Arc::clone(&door),
                objects: Arc::clone(&objects),
                scope,
            }),
        )
        .with_timeout(Duration::from_secs(10))
        .with_retry(single_attempt())
        .depends_on(&[FIND_WORKERS_TO_REMOVE_STEP]),
    )
    .add_step(
        StepDefinition::new(
            REMOVE_WORKERS_FROM_STORE_STEP,
            "Remove workers at the membership door",
            Arc::new(RemoveWorkersFromStore {
                door,
                objects,
                scope,
            }),
        )
        .with_timeout(Duration::from_secs(10))
        .with_retry(single_attempt())
        .depends_on(&[SETTLE_DRAINED_WORKERS_STEP]),
    )
}

const NOT_LEADING: &str = "the membership door does not lead";
const MOVED: &str = "the membership row moved";
const ABSENT: &str = "no row is registered under the URL";

fn failed(step: &str, message: impl Into<String>) -> WorkflowError {
    WorkflowError::StepFailed {
        step_id: StepId::new(step),
        message: message.into(),
    }
}

fn registration_refusal(engine: &str, refusal: MembershipWriteRefused) -> WorkflowError {
    let message = match refusal {
        MembershipWriteRefused::NotRegistrant(why) => why,
        MembershipWriteRefused::Past(past) => format!("{}: {}", past.fact, past.why),
        MembershipWriteRefused::Absent => ABSENT.to_owned(),
        MembershipWriteRefused::NotLeading(_) => NOT_LEADING.to_owned(),
        MembershipWriteRefused::Moved => MOVED.to_owned(),
        MembershipWriteRefused::Stands => {
            format!("Worker {} already exists", Endpoint::redacted_str(engine))
        }
        MembershipWriteRefused::Draining => format!(
            "Worker {} is draining, so the replacement was dropped",
            Endpoint::redacted_str(engine)
        ),
        MembershipWriteRefused::OutOfScope => MembershipWriteRefused::OUT_OF_SCOPE.to_owned(),
    };
    failed(WRITE_WORKERS_TO_STORE_STEP, message)
}

/// The door rechecks the row in its turn, and the holder rechecks the worker.
fn replaced<G: Generation>(
    registry: &WorkerRegistry<G>,
    objects: &Objects<G>,
    workers: &[Arc<dyn Worker>],
    worker_id: &str,
    expected_revision: u64,
) -> WorkflowResult<(RowRevision, Arc<dyn Worker>)> {
    let [worker] = workers else {
        return Err(failed(
            WRITE_WORKERS_TO_STORE_STEP,
            format!(
                "Replacing worker {worker_id} needs exactly one worker, got {}",
                workers.len()
            ),
        ));
    };
    let id = ObjectId::from_string(worker_id.to_owned());
    registry
        .get(&id)
        .filter(|held| held.revision() == expected_revision && held.url() == worker.url())
        .and_then(|held| Some((objects.standing_of(&id, &held)?, held)))
        .ok_or_else(|| {
            failed(
                WRITE_WORKERS_TO_STORE_STEP,
                format!(
                    "Worker {worker_id} at {} is no longer at revision {expected_revision}, \
                     so the replacement was dropped",
                    Endpoint::redacted_str(worker.url())
                ),
            )
        })
}

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRegistrationWorkflowData<H>>
    for WriteWorkersToStore<H::Generation>
{
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRegistrationWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        let data = &mut context.data;
        if data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }
        let workers = data
            .actual_workers
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_owned()))?;
        let maker = registrant_of(&data.asker, &data.config.url)
            .map_err(|why| failed(WRITE_WORKERS_TO_STORE_STEP, why.to_string()))?;
        let (expect, over) = match &data.registration_mode {
            WorkerRegistrationMode::Upsert => (Precondition::Any, None),
            WorkerRegistrationMode::CreateOnly => (Precondition::Absent, None),
            WorkerRegistrationMode::ReplaceById {
                worker_id,
                expected_revision,
            } => {
                let registry = require_host(data.host.as_ref())?.worker_registry();
                let (standing, held) = replaced(
                    registry,
                    &self.objects,
                    workers,
                    worker_id,
                    *expected_revision,
                )?;
                (Precondition::AtRevision(standing), Some(held))
            }
        };
        self.write_at_door(&maker, expect, workers, over.as_ref().map(Over::Replaced))?;
        data.workers = Some(WorkerList::from_workers(workers));
        Ok(StepResult::Success)
    }

    /// Step failures identify retryable refusals by exact message text.
    fn is_retryable(&self, error: &WorkflowError) -> bool {
        matches!(
            error,
            WorkflowError::StepFailed { message, .. }
                if message == NOT_LEADING || message == MOVED
        )
    }
}

impl<G: Generation> WriteWorkersToStore<G> {
    /// The door takes the turn. All ranks dial one address, so the first identifies the engine.
    fn write_at_door(
        &self,
        maker: &Registrant,
        expect: Precondition,
        workers: &[Arc<dyn Worker>],
        over: Option<Over<'_>>,
    ) -> WorkflowResult<Vec<MembershipWriteOutcome>> {
        let first = workers.first();
        let engine = first.map_or("", |worker| engine_of(worker.as_ref()));
        let answer = self.door.found_rows(maker, expect, workers, over);
        answer.map_err(|refusal| registration_refusal(engine, refusal))
    }
}

/// What the registry holds for a removal's worker at a step's second read.
enum Held {
    Is(Arc<dyn Worker>),
    /// Neither ID nor URL resolves. The worker left or a replacement is still being laid.
    Gone,
    /// The ID is gone but the URL has another registration.
    Anew,
}

fn held<G: Generation>(registry: &WorkerRegistry<G>, id: &ObjectId, url: &str) -> Held {
    match registry.get(id) {
        Some(worker) => Held::Is(worker),
        None if registry.get_id_by_url(url).is_some() => Held::Anew,
        None => Held::Gone,
    }
}

fn skipped(url: &str, why: &str) {
    debug!(worker_url = %Endpoint::redacted_str(url), why, "Worker left alone");
}

#[derive(Debug, PartialEq, Eq)]
enum Left {
    Wrote(MembershipWriteOutcome),
    Gone,
    /// A different registration stands under the URL.
    Standing,
    Refused(String),
}

fn removal_answer(
    step: &str,
    url: &str,
    answer: Result<MembershipWriteOutcome, MembershipWriteRefused>,
) -> WorkflowResult<Left> {
    let refused = |why: String| {
        warn!(worker_url = %Endpoint::redacted_str(url), why, "Worker left alone");
        Left::Refused(why)
    };
    Ok(match answer {
        Ok(wrote) => Left::Wrote(wrote),
        Err(MembershipWriteRefused::Moved) => {
            skipped(url, MOVED);
            Left::Standing
        }
        Err(MembershipWriteRefused::Absent) => {
            skipped(url, ABSENT);
            Left::Gone
        }
        Err(MembershipWriteRefused::NotRegistrant(why)) => refused(why),
        Err(MembershipWriteRefused::OutOfScope) => {
            refused(MembershipWriteRefused::OUT_OF_SCOPE.to_owned())
        }
        Err(MembershipWriteRefused::NotLeading(_)) => return Err(failed(step, NOT_LEADING)),
        Err(MembershipWriteRefused::Stands) => {
            return Err(failed(step, "the door answered a removal as an add"))
        }
        Err(MembershipWriteRefused::Draining) => {
            return Err(failed(step, "the door answered a removal as a replacement"))
        }
        Err(MembershipWriteRefused::Past(past)) => {
            return Err(failed(step, format!("{}: {}", past.fact, past.why)))
        }
    })
}

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRemovalWorkflowData<H>>
    for DrainWorkersInStore<H::Generation>
{
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        let data = &mut context.data;
        let registry = require_host(data.host.as_ref())?.worker_registry();
        let workers = data
            .actual_workers_to_remove
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers_to_remove".to_owned()))?;
        let pins = data.config.expected_revisions.as_ref();
        let by = remover_of(&data.asker, self.scope);
        data.drained_workers.clear();
        let mut kept = Vec::with_capacity(workers.len());
        let mut refusal = None;
        for worker in workers {
            let url = worker.url();
            let (id, revision) = match pin(registry, pins, url) {
                Pin::Held { id, revision } => (id, revision),
                // The URL can be registered again between the pin's two reads.
                Pin::Absent => {
                    if registry.get_id_by_url(url).is_some() {
                        skipped(url, "the worker moved after selection");
                        continue;
                    }
                    skipped(url, "no worker stands in the registry");
                    kept.push(Arc::clone(worker));
                    continue;
                }
                Pin::LeftAlone => {
                    skipped(url, "the removal did not name this worker");
                    continue;
                }
            };
            let current = match held(registry, &id, url) {
                Held::Is(current) if current.revision() == revision => current,
                Held::Gone => {
                    skipped(url, "no worker stands in the registry");
                    kept.push(Arc::clone(worker));
                    continue;
                }
                Held::Is(_) | Held::Anew => {
                    skipped(url, "the worker moved after selection");
                    continue;
                }
            };
            let Some(seen) = self.objects.standing_of(&id, &current) else {
                skipped(url, "no row stands for this object");
                kept.push(Arc::clone(worker));
                continue;
            };
            let answer = removal_answer(
                DRAIN_WORKERS_IN_STORE_STEP,
                url,
                self.door.drained(by, url, seen),
            )?;
            match answer {
                Left::Wrote(
                    MembershipWriteOutcome::Draining(_) | MembershipWriteOutcome::Unmoved(_),
                ) => {
                    data.drained_workers.push(current);
                    kept.push(Arc::clone(worker));
                }
                Left::Wrote(_) => {
                    return Err(failed(
                        DRAIN_WORKERS_IN_STORE_STEP,
                        "the door did not answer a drain",
                    ))
                }
                Left::Gone => kept.push(Arc::clone(worker)),
                Left::Standing => {}
                Left::Refused(why) => {
                    refusal.get_or_insert(why);
                }
            }
        }
        if let (true, Some(why)) = (data.drained_workers.is_empty(), refusal) {
            return Err(failed(DRAIN_WORKERS_IN_STORE_STEP, why));
        }
        if kept.len() != workers.len() {
            data.keep_only(kept);
        }
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _: &WorkflowError) -> bool {
        false
    }
}

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRemovalWorkflowData<H>>
    for RemoveWorkersFromStore<H::Generation>
{
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        let data = &mut context.data;
        let registry = require_host(data.host.as_ref())?.worker_registry();
        let by = remover_of(&data.asker, self.scope);
        data.removed_workers.clear();
        let mut standing = Vec::new();
        for worker in &data.drained_workers {
            let url = worker.url();
            let Some(id) = registry.get_id_by_url(url) else {
                skipped(url, "no worker stands in the registry");
                continue;
            };
            let current = match held(registry, &id, url) {
                Held::Is(current) if Arc::ptr_eq(&current, worker) => current,
                Held::Gone => {
                    skipped(url, "no worker stands in the registry");
                    continue;
                }
                Held::Is(_) | Held::Anew => {
                    skipped(url, "the worker moved while draining");
                    standing.push(url.to_owned());
                    continue;
                }
            };
            let Some(seen) = self.objects.standing_of(&id, &current) else {
                skipped(url, "no row stands for this object");
                continue;
            };
            let answer = removal_answer(
                REMOVE_WORKERS_FROM_STORE_STEP,
                url,
                self.door.gone(by, url, seen),
            )?;
            match answer {
                Left::Wrote(MembershipWriteOutcome::Removed(_)) => {
                    data.removed_workers.push(current);
                }
                Left::Wrote(_) => {
                    return Err(failed(
                        REMOVE_WORKERS_FROM_STORE_STEP,
                        "the door did not answer a removal",
                    ))
                }
                Left::Gone => {}
                Left::Standing | Left::Refused(_) => standing.push(url.to_owned()),
            }
        }
        if !standing.is_empty() {
            let kept = data
                .actual_workers_to_remove
                .iter()
                .flatten()
                .filter(|worker| !standing.iter().any(|url| url == worker.url()))
                .map(Arc::clone)
                .collect();
            data.keep_only(kept);
        }
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/steps/tests.rs"]
mod tests;
