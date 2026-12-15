//! The engine over worker lists reads in-flight counts from worker objects. A gateway
//! uses load guards. A controller serves no requests itself, so the store asks
//! [`Objects::count_of`] at booking and updates the count through the handle if present.
//! Never file a lease for a request a guard counts on that object. It would count twice.
//!
//! Each process uses one session key format on its objects. Guards use the original text.
//! Leases use [`Session::text`] for the numeric session to match the engine's lookup
//! for requests counted by held decisions.

use std::sync::Arc;

use smg_worker::{identity::basic::Worker, registry::Generation};

use super::Objects;
use crate::{
    engine::view::{Session, WorkerId},
    tracking::HostCount,
};

/// A lease retains its booking handle until it ends, so it frees the same count even
/// after removal. A replacement that inherits the running state shares that count.
/// For a key's next life, only the new row answers for both lives' leases. An object
/// with independent running state, as on restore, counts only leases booked on it.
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

/// The handle of `object`'s count: made once, where the object is laid.
pub(super) fn of(object: &Arc<dyn Worker>) -> Arc<dyn HostCount> {
    Arc::new(ObjectCount(Arc::clone(object)))
}

impl<G: Generation> Objects<G> {
    /// A host that files leases supplies this reader once at store construction
    /// ([`MemoryStore::counted_by`](crate::store::MemoryStore::counted_by)).
    /// Returns `None` if the holder has no object for `row`.
    /// The caller may hold the lease files' turn. Take only the entries' read lock for
    /// one lookup and leave the count unchanged (see [`Objects`] for lock order).
    pub fn count_of(&self, row: WorkerId) -> Option<Arc<dyn HostCount>> {
        let held = self.held.read();
        let laid = held.objects.get(&row);
        laid.map(|(_, laid)| Arc::clone(&laid.count))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/host_count/tests.rs"]
mod tests;
