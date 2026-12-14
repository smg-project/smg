//! The engine over worker lists reads each worker's in-flight count on its object.
//! The store keeps no count of its own.

use crate::engine::view::Session;

/// When the reader set by [`MemoryStore::counted_by`](crate::store::MemoryStore::counted_by)
/// returns a handle for a lease side, book once and free once on that handle without
/// another lookup. A replacement count inherits no bookings. Dropping the store sends
/// no notifications to counts.
///
/// Each call is one step from any booking thread. Two lease files can book the same
/// worker without waiting for each other. Calls and handle drops run under the lease
/// file's turn and must never call back into the store.
pub trait HostCount: Send + Sync {
    fn booked(&self);

    fn freed(&self);

    /// For leases counted by session, step the session count alongside the worker count.
    /// The key is never [`Session::NONE`]. Use [`Session::text`] so capped sessions read
    /// the same per-worker count. The default tracks no sessions.
    fn session_booked(&self, _session: Session) {}

    /// Undo [`Self::session_booked`] on the same handle.
    fn session_freed(&self, _session: Session) {}
}
