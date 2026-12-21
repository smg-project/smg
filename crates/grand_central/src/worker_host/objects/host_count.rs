//! Never file a lease for a request a guard counts on that object: it would count twice.

use std::sync::Arc;

use smg_worker::{identity::basic::Worker, registry::Generation};

use super::Objects;
use crate::{
    engine::view::{Session, WorkerId},
    tracking::HostCount,
};

/// A lease retains its booking handle until it ends, so it frees the same count even after removal;
/// a replacement that inherits the running state shares that count.
struct ObjectCount(Arc<dyn Worker>);

impl HostCount for ObjectCount {
    fn booked(&self) {
        self.0.increment_load();
    }

    fn freed(&self) {
        self.0.decrement_load();
    }

    fn session_booked(&self, session: Session) {
        let mut text = [0; Session::TEXT_LEN];
        self.0.increment_routing_key_load(session.text(&mut text));
    }

    fn session_freed(&self, session: Session) {
        let mut text = [0; Session::TEXT_LEN];
        self.0.decrement_routing_key_load(session.text(&mut text));
    }
}

pub(super) fn of(object: &Arc<dyn Worker>) -> Arc<dyn HostCount> {
    Arc::new(ObjectCount(Arc::clone(object)))
}

impl<G: Generation> Objects<G> {
    /// The load counter of `row`'s object, or `None` if none is held; a host that files leases
    /// hands this reader to [`MemoryStore::counted_by`](crate::store::MemoryStore::counted_by).
    pub fn count_of(&self, row: WorkerId) -> Option<Arc<dyn HostCount>> {
        let held = self.held.read();
        let laid = held.objects.get(&row);
        laid.map(|(_, laid)| Arc::clone(&laid.count))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/host_count/tests.rs"]
mod tests;
