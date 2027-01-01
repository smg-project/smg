use crate::engine::view::Session;

/// Calls and handle drops run under the lease file's turn and must never call back into the store.
/// Two lease files can book the same worker at once.
pub trait HostCount: Send + Sync {
    fn booked(&self);

    fn freed(&self);

    /// The key is never [`Session::NONE`]; use [`Session::text`] so capped sessions read the same
    /// per-worker count.
    fn session_booked(&self, _session: Session) {}

    /// Undoes one earlier [`Self::session_booked`] call for this session.
    fn session_freed(&self, _session: Session) {}
}
