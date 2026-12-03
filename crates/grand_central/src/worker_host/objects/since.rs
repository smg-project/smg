//! Since when a row's status has stood at this replica: one word beside
//! the row's object, for an operator's read of the health slice.
//!
//! The word holds a status and the instant the holder found the object in
//! it. The holder dates it behind each status write of its own, under the
//! object's mutation lock, with the status the object holds there
//! ([`Since::follow`]). So the instant is never ahead of the move it
//! dates, and a write that leaves the status as it stood moves no instant.
//! A cut laid whole dates every row anew ([`Since::anew`]): its replica
//! may have missed a move there and back.
//!
//! A reader asks the word with the status the object stands in
//! (`Since::of`). Where the two differ a move is under way, or a writer
//! that tells the holder nothing made it, and the word answers nothing: a
//! reader is told no time, never a longer one than the status stood. A
//! move that is taken back needs no write here: the word still names the
//! status the object goes back to.
//!
//! No decision reads the word. The store holds none of it: no row of its
//! table and no event of its journal.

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

/// The instant the words count from: the first one a word asked for.
static BASE: OnceLock<Instant> = OnceLock::new();

/// Where a word's status starts: its high three bits.
const STATUS: u32 = 61;

/// A word's instant, in nanoseconds from [`BASE`]: its low 61 bits, some
/// 73 years of a process. An instant past them is held as this value, and
/// a word that holds it answers no time.
const INSTANT: u64 = (1 << STATUS) - 1;

/// The status a row's object was found in, and since when: see the module.
pub(super) struct Since(AtomicU64);

impl Since {
    /// A word for an object that stands in `status` at `at`.
    pub(super) fn new(status: ObjectStatus, at: Instant) -> Self {
        Self(AtomicU64::new(word(status, at)))
    }

    /// The object holds `status` at `at`, read under its mutation lock
    /// behind a status write. Where the word names that status already
    /// nothing moved, and its instant stands. Else the status stands from
    /// `at`.
    pub(super) fn follow(&self, status: ObjectStatus, at: Instant) {
        if self.0.load(Acquire) >> STATUS != code(status) {
            self.anew(status, at);
        }
    }

    /// The object holds `status` at `at`, read as [`Self::follow`] reads
    /// it, behind a cut laid whole. A cut tells no move its rows missed,
    /// so the status stands from `at` whatever the word names: the time
    /// that stood is not claimed.
    pub(super) fn anew(&self, status: ObjectStatus, at: Instant) {
        self.0.store(word(status, at), Release);
    }

    /// Since when the object has stood in `status`, where the word names
    /// it. `None` where it names another, and where its instant is past
    /// the word's bits.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn of(&self, status: ObjectStatus) -> Option<Instant> {
        let word = self.0.load(Acquire);
        let nanos = word & INSTANT;
        let held = word >> STATUS == code(status) && nanos != INSTANT;
        held.then(|| base() + Duration::from_nanos(nanos))
    }
}

/// The instant the words count from.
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

/// The word of `status` at `at`. An instant earlier than the base counts
/// from the base: a word reads no earlier than its write.
fn word(status: ObjectStatus, at: Instant) -> u64 {
    let nanos = at.saturating_duration_since(base()).as_nanos();
    let nanos = u64::try_from(nanos).unwrap_or(INSTANT).min(INSTANT);
    (code(status) << STATUS) | nanos
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/since/tests.rs"]
mod tests;
