//! The count of a worker's requests in flight, as the leases the store
//! holds on file step it.
//!
//! The store keeps no count of its own. A lease's file keeps, for each
//! side that books a worker, the handle of the count the store's host
//! keeps of that worker ([`HostCount`]), and steps it where the side books
//! and where it books no longer. No decision reads the store for a count:
//! the engine over worker lists reads each worker's count off its object.

use crate::engine::view::Session;

/// The count a store's host keeps of one worker's requests. A controller's
/// worker object counts its requests in flight on itself, and the engine
/// over worker lists reads that count.
///
/// The store asks its host for a worker's count where a lease's side books
/// the worker, through the reader the host gave it
/// ([`MemoryStore::counted_by`](crate::store::MemoryStore::counted_by)),
/// and the lease's file keeps the handle it was answered. It steps the
/// handle once where the side books and once where the side books no
/// longer, whatever door filed, moved or ended the lease. A side frees on
/// the handle it booked and asks for no other. So a lease ends on the
/// count it booked, whatever count its host answers for the worker by
/// then, and a count takes the leases booked on it and none that stood
/// before it.
///
/// Each call is one step, from whichever thread books. Two files book one
/// worker at once and neither waits on the other.
///
/// A lease that counts for its session key steps the session's count on
/// the worker too, beside its plain step: a capped sessions rule reads how
/// many requests of a key stand on each worker.
///
/// The calls and a handle's drop run under the turn of a leases' file:
/// none of them calls the store. A store that is dropped tells its counts
/// nothing.
pub trait HostCount: Send + Sync {
    /// One lease more books the worker.
    fn booked(&self);

    /// One lease that booked the worker books it no longer.
    fn freed(&self);

    /// One lease more of `session` books the worker, never
    /// [`Session::NONE`]. A count that keeps a session's requests on its
    /// worker keeps them under the text [`Session::text`] writes: the
    /// engine over worker lists reads a record's count under that text.
    /// The default keeps no count of a session.
    fn session_booked(&self, _session: Session) {}

    /// One lease of `session` that booked the worker books it no longer:
    /// the twin of [`Self::session_booked`].
    fn session_freed(&self, _session: Session) {}
}
