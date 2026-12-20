use std::sync::Arc;

use crate::{
    engine::view::WorkerId,
    store::workers::{MembershipChange, WorkerRow, WorkerStatus},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Position {
    /// Zero by default. Under a leader, take the next number. Without a term, advance
    /// past the head and all earlier writes made without a term, possibly skipping numbers.
    pub seq: u64,
    /// The term the write at `seq` was made under; `0` before any lease.
    pub term: u64,
}

pub trait Journal: Send + Sync {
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

    fn term_rose(&self, term: u64);

    fn term_followed(&self, at: Position);

    fn head(&self) -> Position;

    fn followed(&self) -> Option<u64>;

    fn led(&self) -> Option<u64> {
        None
    }

    fn released(&self) {}

    fn restart(&self, at: Position) -> bool;
}
