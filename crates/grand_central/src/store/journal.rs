use std::sync::Arc;

use crate::{
    engine::view::WorkerId,
    store::workers::{MembershipChange, WorkerRow, WorkerStatus},
};

/// A replicated write's position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Position {
    /// Zero by default. Under a leader, take the next number. Without a term, advance
    /// past the head and all earlier writes made without a term, possibly skipping numbers.
    pub seq: u64,
    /// The term the write at `seq` was made under; `0` before any lease.
    pub term: u64,
}

/// Write callbacks but [`Journal::released`] run under the membership lock or a lease file's turn:
/// never call into the store, wait for a standby or take a lock a reader may hold for long.
pub trait Journal: Send + Sync {
    /// Journals a membership change; `row` is the resulting row, or `None` on removal, and the
    /// store applies the change only on `true`.
    #[must_use = "a write the journal refuses moves nothing in the store"]
    fn member(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool;

    /// Journals a worker's status change, which the store applies only on `true`; an overload veto
    /// change alone leaves `from` and `to` equal.
    #[must_use = "a write the journal refuses moves nothing in the store"]
    #[expect(
        clippy::too_many_arguments,
        reason = "a status entry's fields, with the write's place and term"
    )]
    fn status(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        models: Arc<[String]>,
    ) -> bool;

    /// After first publication, log the number under the membership lock in order with row writes;
    /// an apply without a term takes no position.
    fn generation(&self, at: Option<Position>, generation: u64);

    /// Called once each time the store's term rises to `term`, under which it then writes.
    fn term_rose(&self, term: u64);

    /// Journals the leader's term start at `at` while that position is still reserved; the store
    /// writes no row.
    fn term_followed(&self, at: Position);

    /// The last write told, with its term.
    fn head(&self) -> Position;

    /// The followed term, or `None` from a take that starts a term until the store follows another
    /// history.
    fn followed(&self) -> Option<u64>;

    /// The highest term this store started, as told by [`Journal::term_rose`], or `None` where the
    /// journal does not track it.
    fn led(&self) -> Option<u64> {
        None
    }

    /// Called without store locks after each journaled write, possibly even after a call that wrote
    /// nothing.
    fn released(&self) {}

    /// Restarts the journal at snapshot position `at`, under the restore locks; `false` refuses
    /// it and stops the whole restore.
    fn restart(&self, at: Position) -> bool;
}
