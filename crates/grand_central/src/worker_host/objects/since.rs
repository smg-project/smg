//! For the operator's health view, the holder keeps a word beside each object recording
//! when this replica observed its status. Decisions never read it. Neither the store
//! nor its journal keeps it. [`Since::follow`], [`Since::anew`] and `Since::of` state the
//! dating rules.

#[cfg(any(test, feature = "controller"))]
use std::time::Duration;
use std::{
    sync::{
        atomic::{
            AtomicU64,
            Ordering::{Acquire, Release},
        },
        OnceLock,
    },
    time::Instant,
};

use smg_worker::worker::WorkerStatus as ObjectStatus;

static BASE: OnceLock<Instant> = OnceLock::new();

const STATUS: u32 = 61;

/// The high three bits hold the status. The low 61 count nanoseconds from [`BASE`],
/// saturating at all ones (about 73 years) to signal an unknown time.
const INSTANT: u64 = (1 << STATUS) - 1;

pub(super) struct Since(AtomicU64);

impl Since {
    pub(super) fn new(status: ObjectStatus, at: Instant) -> Self {
        Self(AtomicU64::new(word(status, at)))
    }

    /// After a status write, sample the status and time under the object's mutation lock
    /// so the timestamp cannot precede the move. An unchanged status keeps its time,
    /// including a move rolled back to the recorded status.
    pub(super) fn follow(&self, status: ObjectStatus, at: Instant) {
        if self.0.load(Acquire) >> STATUS != code(status) {
            self.anew(status, at);
        }
    }

    /// After a whole cut, sample each row as in [`Self::follow`] and reset its time
    /// even on a match. This replica may have missed a change and its reversal.
    pub(super) fn anew(&self, status: ObjectStatus, at: Instant) {
        self.0.store(word(status, at), Release);
    }

    /// Pass the object's current status. A mismatch may mean a move is underway or a writer
    /// bypassed the holder. Return no time then or on overflow, to avoid overstating the age.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn of(&self, status: ObjectStatus) -> Option<Instant> {
        let word = self.0.load(Acquire);
        let nanos = word & INSTANT;
        let held = word >> STATUS == code(status) && nanos != INSTANT;
        held.then(|| base() + Duration::from_nanos(nanos))
    }
}

fn base() -> Instant {
    *BASE.get_or_init(Instant::now)
}

/// A status in a word's high bits. No status reads zero.
const fn code(status: ObjectStatus) -> u64 {
    match status {
        ObjectStatus::Pending => 1,
        ObjectStatus::Ready => 2,
        ObjectStatus::NotReady => 3,
        ObjectStatus::Failed => 4,
        ObjectStatus::Draining => 5,
    }
}

/// The first word initializes the base, so earlier samples read back at that instant.
fn word(status: ObjectStatus, at: Instant) -> u64 {
    let nanos = at.saturating_duration_since(base()).as_nanos();
    let nanos = u64::try_from(nanos).unwrap_or(INSTANT).min(INSTANT);
    (code(status) << STATUS) | nanos
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/since/tests.rs"]
mod tests;
