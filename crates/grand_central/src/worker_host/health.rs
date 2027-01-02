//! Hosts must give successive lives at the same key distinct incarnations to keep a previous
//! object's status out of a new row.

use std::sync::Arc;

use smg_worker::{
    connection::http_client::LazyHttpClient,
    health::port::{HealthSink, ProbeAnswer},
    registry::{Generation, WorkerId as ObjectId},
    worker::WorkerStatus as ObjectStatus,
};

use super::{Lead, Objects};
use crate::store::MemoryStore;

/// A passing probe writes a changed, nonempty KV engine id under the term before it is judged:
/// followers must see the id before any status from the probe.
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

    fn publish_status(
        &self,
        worker_id: &ObjectId,
        revision: u64,
        answer: ProbeAnswer,
    ) -> ProbeAnswer {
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
        let answer = self
            .objects
            .registry()
            .probe_outcome(worker_id, passed, built, launched);
        self.publish_status(worker_id, built, answer)
    }

    fn hold_for_kv_refresh(&self, worker_id: &ObjectId, revision: u64) -> Option<ProbeAnswer> {
        if !self.leads() {
            return Some(ProbeAnswer::Stale);
        }
        let answer = self
            .objects
            .registry()
            .hold_for_kv_refresh(worker_id, revision)
            .unwrap_or(ProbeAnswer::Stale);
        Some(self.publish_status(worker_id, revision, answer))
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

    fn http2_probe_client(&self, worker_id: &ObjectId) -> Option<Arc<LazyHttpClient>> {
        self.leads()
            .then(|| self.objects.http2_probe_client(worker_id))
            .flatten()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/health/tests.rs"]
mod tests;
