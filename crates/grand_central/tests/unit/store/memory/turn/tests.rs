//! What the cases read of the files' turns: a sweep's admission in its two
//! steps, the watches and the workers, and a hand that read a cleared watch.

use std::{sync::atomic::Ordering::SeqCst, time::Instant};

use super::{Entry, Hand, LeaseId, MemoryStore, Said, Turn};

impl MemoryStore {
    /// A hand whose read of the watch flag missed the clear of a rest
    /// ([`super::AtWork::rest`]): its frame lands after the rest's last
    /// apply and stays in the ring, as at a watched file. No test can force
    /// that read, so the cases lay its outcome.
    pub(in crate::store::memory) fn hand_past_a_cleared_watch(
        &self,
        hand: &Hand,
        lease: LeaseId,
        said: Said,
    ) {
        let at = self.file_of(lease);
        let frame = (hand.gateway, lease, Entry::Said(said));
        let written = self.files[at].shown.hands.write(frame);
        assert!(written.is_ok(), "the case's ring has room");
        hand.mark(at);
    }

    /// A sweep's admission to the file at `at` in its two steps, which
    /// [`MemoryStore::sweep_turn`] calls one behind the other. `between`
    /// runs between them where the first read says yes, and says whether
    /// the second step is taken. Answers the first read's word, and the
    /// second step's answer where it was taken: `Some(None)` where its
    /// read under the turn found another thread at work.
    pub(in crate::store::memory) fn sweep_in_steps(
        &self,
        at: usize,
        now: Instant,
        between: impl FnOnce() -> bool,
    ) -> (bool, Option<Option<Turn<'_>>>) {
        let Some(asked) = self.sweep_asked(at, now) else {
            return (false, None);
        };
        if !between() {
            return (true, None);
        }
        (true, Some(self.sweep_taken(asked)))
    }

    /// Lays the file at `at` as a holder leaves it between its count of a frame taken and the
    /// frame's pop (`between`), or puts the count back. No test can stop a holder there.
    #[cfg(feature = "controller")]
    pub(in crate::store) fn between_count_and_pop(&self, at: usize, between: bool) {
        let taken = &self.files[at].progress.taken;
        let count = taken.load(SeqCst);
        taken.store(if between { count + 1 } else { count - 1 }, SeqCst);
    }

    /// How many files show a watch, for the cases: no door of the store
    /// tells it.
    pub(crate) fn watches(&self) -> usize {
        let files = self.files.iter();
        files.filter(|file| file.shown.watched.load(SeqCst)).count()
    }

    /// How many files show a thread at work, for the cases: no door of the
    /// store tells it.
    pub(crate) fn working(&self) -> usize {
        let files = self.files.iter();
        files.filter(|file| file.has_worker()).count()
    }
}
