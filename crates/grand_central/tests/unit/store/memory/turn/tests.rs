//! What the cases read of the files' turns: a sweep's admission in its two
//! steps, the watches and the workers.

use std::{sync::atomic::Ordering::SeqCst, time::Instant};

use super::{MemoryStore, Turn};

impl MemoryStore {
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
