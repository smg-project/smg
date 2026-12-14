//! A worker object's own count of requests in flight, stepped by the
//! leases the store holds on file.
//!
//! The engine over worker lists reads each worker's count off its object.
//! In a gateway's own process a request's load guard moves that count. A
//! controller serves no request itself: what it knows of a request is the
//! lease it filed. So the holder keeps, beside each object it lays, the
//! handle of that object's count ([`HostCount`]), and answers a row with it
//! ([`Objects::count_of`]). The store asks where a lease books the row's
//! worker, and the lease's file steps the object's count through the
//! handle, there and where the lease frees the worker.
//!
//! A host that serves requests itself counts each by its load guard and
//! files no lease for it: a lease filed for a request a guard counts is
//! counted twice on the object.
//!
//! The object's count of one session key's requests moves the same way.
//! A guard counts a request under its key's text. A lease carries its
//! session as a number, so the store's step counts it under that number
//! written as text. One object stands in one process, which counts by
//! guards or by leases: the two texts never meet on it.

use std::sync::Arc;

use smg_worker::{identity::basic::Worker, registry::Generation};

use super::Objects;
use crate::{
    engine::view::{Session, WorkerId},
    tracking::HostCount,
};

/// The count of the object laid for a row: the object itself.
///
/// A lease's file keeps the handle from the lease's booking to its end,
/// and the handle keeps its object. So a lease booked on an object that
/// left frees on that object's count. An object laid in another's place
/// takes the standing object's running state, its count with it: the two
/// step one number, and a lease booked on either reads on the one that
/// stands. A key's next life is laid so: it reads the leases of the life
/// before it, and the old row's entry leaves, so one row answers that
/// number. An object with a running state of its own, as a restore lays
/// one, counts the leases booked on it and none that stood before it.
struct ObjectCount(Arc<dyn Worker>);

impl HostCount for ObjectCount {
    fn booked(&self) {
        self.0.increment_load();
    }

    fn freed(&self) {
        self.0.decrement_load();
    }

    /// The object counts a key's requests under a text. A lease names its
    /// session by a number, so the count stands under that number as
    /// [`Session::text`] writes it, the text the engine's reader asks
    /// under for a request whose held decisions count it.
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
    /// The handle of the count of the object that stands for `row`, and
    /// none for a row the holder holds no object for. It is what a store's
    /// reader of its workers' counts answers: a host that files leases
    /// over this holder hands the store the reader once, where it builds
    /// the store ([`MemoryStore::counted_by`](crate::store::MemoryStore::counted_by)).
    ///
    /// One read of the entry under its read lock, one lookup by the row's
    /// id, a leaf: the caller may hold a turn of the leases' files. No
    /// count is stepped here, and no other lock is taken (the order of the
    /// locks is said once, at the holder's turn).
    pub fn count_of(&self, row: WorkerId) -> Option<Arc<dyn HostCount>> {
        let held = self.held.read();
        let laid = held.objects.get(&row);
        laid.map(|(_, laid)| Arc::clone(&laid.count))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/host_count/tests.rs"]
mod tests;
