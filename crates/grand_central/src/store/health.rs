#![expect(
    clippy::exhaustive_enums,
    reason = "the store's copy of this worker data leaves the crate, and its types with it"
)]

use crate::store::workers::WorkerStatus;

/// Outcome of [`MemoryStore::gateway_veto_noted`](crate::store::MemoryStore::gateway_veto_noted).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VetoWrite {
    Written,
    /// The note says a veto still stands but the store has no live veto for it; nothing is written.
    Left,
    NoRow,
}

/// Outcome and status at the time `MemoryStore::status_told` judged the write.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HealthWrite {
    Moved {
        from: WorkerStatus,
        to: WorkerStatus,
    },
    Stood(WorkerStatus),
    /// A revision mismatch or failed leadership or journal check drops the write.
    /// No status is returned or successor updated. Membership supplies the revision.
    Stale,
    NoRow,
}

impl HealthWrite {
    /// Returns the previous status first, then the new one, only for a transition.
    pub fn moved(self) -> Option<(WorkerStatus, WorkerStatus)> {
        match self {
            Self::Moved { from, to } => Some((from, to)),
            Self::Stood(_) | Self::Stale | Self::NoRow => None,
        }
    }

    /// The status at judgment, or `None` for a stale write or a missing row.
    pub fn stands(self) -> Option<WorkerStatus> {
        match self {
            Self::Moved { to: status, .. } | Self::Stood(status) => Some(status),
            Self::Stale | Self::NoRow => None,
        }
    }
}

#[cfg(feature = "worker-host")]
#[derive(Clone, Copy)]
pub(crate) struct LeadWord<'a> {
    /// The holder checks leadership under the worker object's lock.
    /// The store checks it under the membership lock.
    pub(crate) leads: &'a dyn Fn() -> bool,
    pub(crate) term: Option<u64>,
}

#[cfg(feature = "worker-host")]
impl<'a> LeadWord<'a> {
    pub(crate) fn of(leads: &'a dyn Fn() -> bool) -> Self {
        Self { leads, term: None }
    }
}

#[cfg(feature = "worker-host")]
impl LeadWord<'static> {
    pub(crate) const FREE: Self = Self {
        leads: &always,
        term: None,
    };
}

#[cfg(feature = "worker-host")]
fn always() -> bool {
    true
}
