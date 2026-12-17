//! The worker health sink of a replica that keeps its workers in the store.
//!
//! The registry judges probes on the object under its mutation lock. `Objects::tell_status`
//! takes that lock again to report the current status. Readers may see a probe's move between
//! turns even if it is rolled back. Registry subscribers hear both moves in that case.
//!
//! A refused status write makes the outcome stale. Under the same lock, restore the object's
//! status from the row at its build revision because a new leader may have changed that status.
//! Without such a row, restore the previous status only if the object still holds the probe's
//! change. A missing or replaced object cannot be rolled back here. See `Objects::status_under`.
//!
//! The store checks row id and revision. Hosts must give successive lives at the same key
//! distinct incarnations to keep a previous object's status out of a new row.

use std::sync::Arc;

use smg_worker::{
    health::port::{HealthSink, ProbeAnswer},
    registry::{Generation, WorkerId as ObjectId},
    worker::WorkerStatus as ObjectStatus,
};

use super::{Lead, Objects};
use crate::store::MemoryStore;

/// A replica's health sink. An accepted connect makes the object ready unless already ready
/// or draining. A passing probe may refresh the KV transfer engine id after recovery. Write
/// a changed, nonempty id under the term before judging the probe on the rebuilt object. Followers
/// must see that id before any status from the probe. If leadership ends between writes,
/// the id stands without the probe's status. If the id write fails, the outcome is stale
/// and the next passing probe retries.
pub struct HealthAdapter<G> {
    objects: Arc<Objects<G>>,
    store: Arc<MemoryStore>,
    lead: Arc<dyn Lead>,
    term: u64,
}

impl<G: Generation> HealthAdapter<G> {
    /// Check `lead` before passing on a verdict and again under the object and store locks.
    /// A term that ends while the write waits cannot publish the status.
    pub fn new(
        objects: Arc<Objects<G>>,
        store: Arc<MemoryStore>,
        lead: Arc<dyn Lead>,
        term: u64,
    ) -> Self {
        Self {
            objects,
            store,
            lead,
            term,
        }
    }

    fn leads(&self) -> bool {
        self.lead.term() == Some(self.term)
    }

    fn judged(
        &self,
        worker_id: &ObjectId,
        passed: bool,
        revision: u64,
        launched: ObjectStatus,
    ) -> ProbeAnswer {
        let registry = self.objects.registry().as_ref();
        let answer = HealthSink::probe_outcome(registry, worker_id, passed, revision, launched);
        let ProbeAnswer::Moved { old, new } = answer else {
            return answer;
        };
        let leads = || self.leads();
        let told = self
            .objects
            .tell_status(&self.store, worker_id, revision, (old, new), &leads);
        if told.stands().is_some() {
            return answer;
        }
        ProbeAnswer::Stale
    }
}

impl<G: Generation> HealthSink for HealthAdapter<G> {
    fn probe_outcome(
        &self,
        worker_id: &ObjectId,
        passed: bool,
        revision: u64,
        launched: ObjectStatus,
    ) -> ProbeAnswer {
        if !self.leads() {
            return ProbeAnswer::Stale;
        }
        let judged_at = if passed {
            self.objects
                .tell_engine_id(&self.store, worker_id, revision, self.term)
        } else {
            Some(revision)
        };
        let Some(built) = judged_at else {
            return ProbeAnswer::Stale;
        };
        self.judged(worker_id, passed, built, launched)
    }

    fn connected(
        &self,
        worker_id: &ObjectId,
        revision: u64,
    ) -> Option<(ObjectStatus, ObjectStatus)> {
        if !self.leads() {
            return None;
        }
        let leads = || self.leads();
        self.objects
            .connect(&self.store, worker_id, revision, &leads)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/health/tests.rs"]
mod tests;
