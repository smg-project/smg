//! The word holds the count above its low bit; the low bit says a reader is parked.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use tokio::sync::Notify;

const PARKED: u64 = 1;
const ONE_WRITE: u64 = 2;

/// Writes that may have moved an engine's load figures, counted, with a wait for the next one.
#[derive(Clone, Debug, Default)]
pub struct LoadSignal(Arc<Count>);

#[derive(Debug, Default)]
struct Count {
    word: AtomicU64,
    parked: Notify,
}

impl LoadSignal {
    /// Counts a write, made before this call, that may have moved the figures.
    #[inline]
    pub fn bump(&self) {
        let before = self.0.word.fetch_add(ONE_WRITE, Ordering::AcqRel);
        if before & PARKED != 0 {
            self.wake();
        }
    }

    #[cold]
    fn wake(&self) {
        if self.0.word.fetch_and(!PARKED, Ordering::AcqRel) & PARKED != 0 {
            self.0.parked.notify_waiters();
        }
    }

    /// Take it before reading the figures and pass it to [`changed`](Self::changed) after.
    pub fn version(&self) -> u64 {
        self.0.word.load(Ordering::Acquire) / ONE_WRITE
    }

    /// Returns at once if a write came after `seen`; cancel-safe, as an abandoned wait leaves the
    /// bit set and the next write clears it for nothing.
    pub async fn changed(&self, seen: u64) {
        loop {
            if self.version() != seen {
                return;
            }
            // Registered before the bit is set: a write that finds the bit wakes this wait; an
            // earlier write moved the count.
            let notified = self.0.parked.notified();
            let word = self.0.word.fetch_or(PARKED, Ordering::AcqRel);
            if word / ONE_WRITE != seen {
                return;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_write_counts_once() {
        let signal = LoadSignal::default();
        assert_eq!(signal.version(), 0);
        signal.bump();
        signal.clone().bump();
        assert_eq!(signal.version(), 2, "clones share the count");
    }

    #[tokio::test(start_paused = true)]
    async fn a_write_before_the_wait_returns_it_at_once() {
        let signal = LoadSignal::default();
        let seen = signal.version();
        signal.bump();
        tokio::time::timeout(Duration::from_millis(1), signal.changed(seen))
            .await
            .expect("the write came before the wait");
    }

    #[tokio::test(start_paused = true)]
    async fn a_write_wakes_every_parked_reader() {
        let signal = LoadSignal::default();
        let seen = signal.version();
        let readers: Vec<_> = (0..3)
            .map(|_| {
                let signal = signal.clone();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "each reader is joined below, before the test ends"
                )]
                tokio::spawn(async move { signal.changed(seen).await })
            })
            .collect();
        tokio::task::yield_now().await;
        assert!(readers.iter().all(|reader| !reader.is_finished()));
        signal.bump();
        signal.bump();
        for reader in readers {
            tokio::time::timeout(Duration::from_millis(1), reader)
                .await
                .expect("woken")
                .expect("the reader ran");
        }
        assert_eq!(signal.version(), seen + 2);
    }

    #[tokio::test(start_paused = true)]
    async fn no_write_no_wake() {
        let signal = LoadSignal::default();
        let seen = signal.version();
        assert!(
            tokio::time::timeout(Duration::from_secs(60), signal.changed(seen))
                .await
                .is_err(),
            "nothing wrote"
        );
        signal.bump();
        tokio::time::timeout(Duration::from_millis(1), signal.changed(seen))
            .await
            .expect("the write is seen");
    }
}
