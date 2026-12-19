//! Whether a leader's list of workers is proven (design 10.3).
//!
//! A replica that first takes the lead over a store with no row leads a list nobody has proven:
//! its registrations are still to come. A gateway that followed the run before holds a list proven
//! then, and is better served by it until the new one is proven. One atomic word says where the
//! list stands; an unsynced takeover is the one way back from proven to unproven. A proven list
//! costs a reader one load.
//!
//! - **Unproven**, from [`MemoryStore::lead_taken`], and for [`UNPROVEN_FOR`] at most from where
//!   the replica's lead first opens ([`MemoryStore::lead_opened`]); until then the word has no
//!   bound. A first take over existing rows leaves the list proven only if the standby was synced.
//!   A later own take or opening turns nothing: the word keeps its first bound. While it stands,
//!   a request that finds no worker to judge is answered `Busy`, not shed
//!   ([`MemoryStore::list_unproven`]): the worker may still register.
//! - **Holding**, from the first watch the leader holds for the word
//!   ([`MemoryStore::holds_watch`]): the leader decides nothing ([`MemoryStore::decides_nothing`])
//!   until the list is proven, and the word stays holding across a cut and reopened watch.
//! - **Proven**, until an unsynced takeover: by the proof ([`MemoryStore::list_proof`]), by a
//!   leader's history followed over a row ([`MemoryStore::leader_followed`]), or by the bound.
//!   Every reader holds the word to the bound itself, so none waits on a task.

use std::{
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

use super::MemoryStore;
use crate::store::WorkerStatus;

/// Longest an unproven list stays so, from where its lead first opens; no option sets it. Twice
/// the default check interval: a row proves on its second passed probe (60 s by the default
/// policy, plus 5 s a probe), and a large fleet registers over seconds. A list not proven by then
/// is told as it stands: no worker holds a gateway longer.
const UNPROVEN_FOR: Duration = Duration::from_secs(120);

/// No take yet: the word's default.
const UNBORN: u64 = 0;

/// The list is proven until an unsynced takeover resets the word.
const PROVEN: u64 = 1;

/// The low bit of an unproven word: the leader holds a watch for it. The bits above it are the
/// bound, in the store's clock. An unproven word is above [`PROVEN`] whatever this bit says.
const HOLDING: u64 = 1;

/// The bound of an unproven word whose replica's lead has not opened: none. No clock reads it
/// passed.
const UNDATED: u64 = u64::MAX >> 1;

impl MemoryStore {
    /// This replica takes the lead under `term`, ahead of the term's rise ([`Self::set_term`]).
    ///
    /// An unsynced take (`!synced`) leaves the list unproven with no bound until the lead opens,
    /// even over existing rows or an earlier proof, unless the journal already followed `term` or
    /// higher. Otherwise the first take proves a non-empty list and later takes keep the word and
    /// its first bound.
    pub(crate) fn lead_taken(&self, term: u64, synced: bool) {
        // Locked until the word is born: a leader's rows laid meanwhile are read here, or their
        // lay reads the word born here.
        let mut workers = self.workers.lock();
        if !synced {
            if self
                .journal
                .as_ref()
                .and_then(|journal| journal.followed())
                .is_some_and(|followed| followed >= term)
            {
                return;
            }
            workers.unsynced_term = workers.unsynced_term.max(term);
            workers.list_epoch += 1;
            self.list_word.store(UNDATED << 1, Relaxed);
            return;
        }
        let empty = workers.rows.is_empty();
        let born = if empty { UNDATED << 1 } else { PROVEN };
        let _ = self
            .list_word
            .compare_exchange(UNBORN, born, Relaxed, Relaxed);
    }

    /// The elector says this replica's lead opens at `now`. The first opening dates an unproven
    /// word ([`UNPROVEN_FOR`] after `now`). Dated here, not at the take: a take may wait one renew
    /// deadline to lead, and one whose writes return past that deadline leads nothing, so a bound
    /// from the take would pass with nothing to prove the list; no row is written ahead of the
    /// opening. A replica that opens no lead keeps the word with no bound. A later opening turns
    /// nothing: the word keeps its first bound, and a watch held ahead of the date stays held.
    pub(crate) fn lead_opened(&self, now: Instant) {
        let until = self.micros(now + UNPROVEN_FOR) << 1;
        let _ = self.list_word.try_update(Relaxed, Relaxed, |word| {
            (word >> 1 == UNDATED).then_some(until | (word & HOLDING))
        });
    }

    pub(crate) fn list_unproven(&self, now: Instant) -> bool {
        let word = self.list_word.load(Relaxed);
        word > PROVEN && self.micros(now) < word >> 1
    }

    /// Whether the word was born unproven and no look has turned it, whatever the clock reads: a
    /// bound that passed between two turns of the feed's task still gets its look.
    pub(crate) fn list_owes_a_look(&self) -> bool {
        self.list_word.load(Relaxed) > PROVEN
    }

    /// Whether a leader holds a watch at `now` that resumes from a place of another history, while
    /// the list is unproven. The first such watch turns the word to holding. A watch that resumes
    /// from a place the leader's own log passed is never asked here: it turns no word.
    pub(crate) fn holds_watch(&self, now: Instant) -> bool {
        if !self.list_unproven(now) {
            return false;
        }
        // A word that turned to proven in between stands: the bit is that word's own.
        self.list_word.fetch_or(HOLDING, Relaxed);
        true
    }

    /// Whether a leader that held a watch for an unproven list decides nothing at `now`.
    pub(crate) fn decides_nothing(&self, now: Instant) -> bool {
        let word = self.list_word.load(Relaxed);
        word > PROVEN && word & HOLDING != 0 && self.micros(now) < word >> 1
    }

    /// An empty list may still await registrations; an unopened lead has not reconciled stale rows.
    /// Once open with a row standing and none pending, only membership or status changes restart
    /// the wait. Load alone says nothing about list stability.
    pub(crate) fn list_proof(&self) -> Option<u64> {
        let workers = self.workers.lock();
        if self.list_word.load(Relaxed) >> 1 == UNDATED {
            return None;
        }
        let mut rows = workers.rows.values();
        let proven =
            !workers.rows.is_empty() && rows.all(|row| row.status() != WorkerStatus::Pending);
        proven.then_some(workers.list_epoch)
    }

    pub(crate) fn list_proven(&self) {
        self.list_word.store(PROVEN, Relaxed);
    }

    /// Marks the list proven only if `list_epoch` still matches `epoch` and the lead is dated.
    pub(crate) fn list_proven_at(&self, epoch: u64) -> bool {
        let workers = self.workers.lock();
        let word = self.list_word.load(Relaxed);
        if workers.list_epoch != epoch || word <= PROVEN || word >> 1 == UNDATED {
            return false;
        }
        self.list_word.store(PROVEN, Relaxed);
        true
    }

    #[cfg(test)]
    pub(crate) fn lock_workers(&self) -> impl Drop + '_ {
        self.workers.lock()
    }

    /// Marks the list proven only if its unproven bound has passed at `now`.
    pub(crate) fn list_bound_passed(&self, now: Instant) -> bool {
        let now = self.micros(now);
        self.list_word
            .try_update(Relaxed, Relaxed, |word| {
                (word > PROVEN && now >= word >> 1).then_some(PROVEN)
            })
            .is_ok()
    }

    /// The store followed a leader's event of `term`: a restore, a followed membership change that
    /// landed, or a followed term start that raised the term. It holds that leader's rows and their
    /// statuses, so a row that stands proves the list, as at a first take. Not where the store's
    /// own write stands at its journal's head below `term`, or an unsynced takeover began at or
    /// above `term`.
    pub(super) fn leader_followed(&self, term: u64) {
        if self.list_word.load(Relaxed) <= PROVEN {
            return;
        }
        // Under the membership lock, which every row's write holds while its journal places it:
        // such a write stands at the head, under no term or a lower one.
        let workers = self.workers.lock();
        if workers.unsynced_term != 0 && term <= workers.unsynced_term {
            return;
        }
        let head = self.journal.as_ref().map(|journal| journal.head());
        if head.is_none_or(|head| head.term >= term) && !workers.rows.is_empty() {
            self.list_proven();
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/store/memory/list_proof/tests.rs"]
mod tests;
