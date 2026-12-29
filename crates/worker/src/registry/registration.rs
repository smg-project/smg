use uuid::Uuid;
#[cfg(feature = "workflow")]
use {
    super::{Generation, RegisteredWorker, Worker, WorkerRegistry, WorkerStatus},
    std::sync::Arc,
};

use super::WorkerId;

/// Names one registration even across same-ID replacements and registry restarts.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RegistrationTarget {
    pub(super) worker_id: WorkerId,
    pub(super) registration_revision: u64,
    pub(super) registry_instance_id: Uuid,
}

impl RegistrationTarget {
    /// The registry row named by the request.
    pub fn worker_id(&self) -> &WorkerId {
        &self.worker_id
    }

    /// The immutable registration revision, not the mutable worker revision.
    pub fn registration_revision(&self) -> u64 {
        self.registration_revision
    }

    /// The instance that issued this revision.
    pub fn registry_instance_id(&self) -> Uuid {
        self.registry_instance_id
    }
}

#[cfg(feature = "workflow")]
impl<G: Generation> WorkerRegistry<G> {
    /// Caller holds the ID's mutation lock through the conditional write.
    fn matching_registration_locked(
        &self,
        target: &RegistrationTarget,
    ) -> Option<RegisteredWorker> {
        if target.registry_instance_id != self.registration_instance_id {
            return None;
        }
        let row = self.registration(&target.worker_id)?;
        let revision = row
            .dispatch
            .removal_revision(row.worker.as_ref(), self.origin_of(&target.worker_id))?;
        (revision == target.registration_revision).then_some(row)
    }

    pub(crate) fn current_registration(
        &self,
        target: &RegistrationTarget,
    ) -> Option<Arc<dyn Worker>> {
        let lock = self.mutation_lock_for(&target.worker_id);
        let _guard = lock.lock();
        self.matching_registration_locked(target)
            .map(|row| row.worker)
    }

    pub(crate) fn fence_registration(
        &self,
        target: &RegistrationTarget,
    ) -> Option<(Arc<dyn Worker>, WorkerStatus)> {
        self.transition_under_lock(&target.worker_id, None, |_| {
            let Some(row) = self.matching_registration_locked(target) else {
                return (None, None);
            };
            let previous = row.worker.status();
            // Upgrade an ordinary pause even when the status write would be a no-op.
            row.dispatch.fence();
            (Some((row.worker, previous)), Some(WorkerStatus::Draining))
        })?
        .0
    }

    pub(crate) fn remove_registration(
        &self,
        target: &RegistrationTarget,
    ) -> Option<Arc<dyn Worker>> {
        self.remove_if(&target.worker_id, |_| {
            self.matching_registration_locked(target).is_some()
        })
    }
}
