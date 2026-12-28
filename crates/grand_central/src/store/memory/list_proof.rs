use std::{
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

use super::MemoryStore;
use crate::store::WorkerStatus;

const UNPROVEN_FOR: Duration = Duration::from_secs(120);

const UNBORN: u64 = 0;

const PROVEN: u64 = 1;

/// An unproven word is above PROVEN whatever this holding bit says.
const HOLDING: u64 = 1;

const UNDATED: u64 = u64::MAX >> 1;

impl MemoryStore {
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

    /// The unproven bound is dated here and not at the take, because a take may wait one renew
    /// deadline to lead, and a bound from the take would pass with nothing to prove the list.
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

    pub(crate) fn list_owes_a_look(&self) -> bool {
        self.list_word.load(Relaxed) > PROVEN
    }

    /// A watch that resumes from a place the leader's own log passed is never asked here: it turns
    /// no word.
    pub(crate) fn holds_watch(&self, now: Instant) -> bool {
        if !self.list_unproven(now) {
            return false;
        }
        self.list_word.fetch_or(HOLDING, Relaxed);
        true
    }

    pub(crate) fn decides_nothing(&self, now: Instant) -> bool {
        let word = self.list_word.load(Relaxed);
        word > PROVEN && word & HOLDING != 0 && self.micros(now) < word >> 1
    }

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

    pub(crate) fn list_bound_passed(&self, now: Instant) -> bool {
        let now = self.micros(now);
        self.list_word
            .try_update(Relaxed, Relaxed, |word| {
                (word > PROVEN && now >= word >> 1).then_some(PROVEN)
            })
            .is_ok()
    }

    pub(super) fn leader_followed(&self, term: u64) {
        if self.list_word.load(Relaxed) <= PROVEN {
            return;
        }
        // Under the membership lock, which every row's write holds while its journal places it.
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
