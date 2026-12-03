//! The gateways' standing masks (design 10.2, the health row): what a
//! write of one found. A worker's status is its worker object's word: the
//! holder of the objects tells the store each one
//! (`MemoryStore::status_told`).

#![expect(
    clippy::exhaustive_enums,
    reason = "the store's copy of this worker data leaves the crate, and its types with it"
)]

use crate::store::workers::WorkerStatus;

/// What a noted write of a gateway's veto found
/// ([`MemoryStore::gateway_veto_noted`](crate::store::MemoryStore::gateway_veto_noted)).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VetoWrite {
    /// The end is written, or the veto cleared.
    Written,
    /// The note says an end stands and the store shows none: the worker's
    /// row left since the note was written and took its vetoes with it.
    /// Nothing is written.
    Left,
    /// A veto for a worker without a row: nothing is written.
    NoRow,
}

/// What a told status found (`MemoryStore::status_told`): what happened to
/// the write, and the status that stands where the write was judged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HealthWrite {
    /// The status moved: `from` is the one the row left, `to` the one that
    /// stands.
    Moved {
        from: WorkerStatus,
        to: WorkerStatus,
    },
    /// The write was judged and the status stands.
    Stood(WorkerStatus),
    /// The row left the revision the write was read under: the write is
    /// dropped, never applied to a successor. It was judged against
    /// nothing, so it says no status; the row's revision is the membership
    /// door's to say.
    Stale,
    /// A write for a worker without a row: nothing is written.
    NoRow,
}

impl HealthWrite {
    /// The transition, where the status moved: the status the row left,
    /// then the one that stands.
    pub fn moved(self) -> Option<(WorkerStatus, WorkerStatus)> {
        match self {
            Self::Moved { from, to } => Some((from, to)),
            Self::Stood(_) | Self::Stale | Self::NoRow => None,
        }
    }

    /// The status that stands where the write was judged: none for a stale
    /// write and for a worker without a row.
    pub fn stands(self) -> Option<WorkerStatus> {
        match self {
            Self::Moved { to: status, .. } | Self::Stood(status) => Some(status),
            Self::Stale | Self::NoRow => None,
        }
    }
}

/// A status writer's word of its lead (`MemoryStore::status_told`): its own
/// read of whether it leads still, and the term that read speaks of where
/// the writer names one.
#[cfg(feature = "worker-host")]
#[derive(Clone, Copy)]
pub(crate) struct LeadWord<'a> {
    /// Whether the writer leads still, by its own read. The holder of the
    /// worker objects asks it under an object's lock, and the store asks
    /// it behind its membership lock.
    pub(crate) leads: &'a dyn Fn() -> bool,
    /// The term the write is made under. The journal compares it in the
    /// take of its lock that gives the event its place. A writer with no
    /// term names none, and its write is journaled as the store's own.
    pub(crate) term: Option<u64>,
}

#[cfg(feature = "worker-host")]
impl<'a> LeadWord<'a> {
    /// The word of a writer that names no term: `leads`, its own read.
    pub(crate) fn of(leads: &'a dyn Fn() -> bool) -> Self {
        Self { leads, term: None }
    }
}

#[cfg(feature = "worker-host")]
impl LeadWord<'static> {
    /// The word of a writer with no term to end: it always holds.
    pub(crate) const FREE: Self = Self {
        leads: &always,
        term: None,
    };
}

#[cfg(feature = "worker-host")]
fn always() -> bool {
    true
}
