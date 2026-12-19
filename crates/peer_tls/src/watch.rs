//! The watch over the files: a reload at every change of their directories,
//! and at a fixed interval under that, since a file event can be lost. At a
//! longer interval it checks the live connections with no file changed,
//! since a certificate runs out of date on its own.

use std::time::Duration;

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::{
    sync::mpsc,
    task::{spawn_blocking, JoinHandle},
    time::{interval, interval_at, sleep, Instant, MissedTickBehavior},
};
use tracing::warn;

use crate::trust::PeerTrust;

/// How often the files are read again whether or not an event came.
pub const POLL_INTERVAL: Duration = Duration::from_secs(5);

/// How often every live connection is checked again with no file changed:
/// how long a connection takes new work, at most, after its peer's
/// certificate ran out of date ([`Live::retired`](crate::Live::retired)).
/// A check costs the signatures of one chain for each connection.
pub const RECHECK_INTERVAL: Duration = Duration::from_secs(60);

/// How long a burst of file events is left to end before the files are
/// read: a set written in steps is then read once, whole.
pub const SETTLE: Duration = Duration::from_millis(200);

/// The watch over the files of a [`PeerTrust`]. It ends when dropped.
#[derive(Debug)]
pub struct Watch {
    task: JoinHandle<()>,
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl PeerTrust {
    /// Starts the watch: the files are read again at every change of their
    /// directories and every [`POLL_INTERVAL`], and the live connections
    /// are checked again every [`RECHECK_INTERVAL`]. It runs on the calling
    /// task's runtime until the [`Watch`] is dropped.
    pub fn watch(&self) -> Watch {
        self.watch_with(true, RECHECK_INTERVAL)
    }

    /// The watch, with or without file events over its interval, and with
    /// the live connections checked again every `recheck`.
    pub(crate) fn watch_with(&self, events: bool, recheck: Duration) -> Watch {
        let trust = self.clone();
        let (wake, mut woken) = mpsc::channel::<()>(1);
        // A directory that cannot be watched leaves its files to the
        // interval alone.
        let watcher = events.then(|| watch_directories(&trust, wake.clone()));
        #[expect(
            clippy::disallowed_methods,
            reason = "the watch lives as long as its handle, which aborts it; it holds no request"
        )]
        let task = tokio::spawn(async move {
            // Held so the events keep coming, and so the channel stays open
            // when there is no watcher.
            let _watcher = (watcher, wake);
            let mut poll = interval(POLL_INTERVAL);
            poll.set_missed_tick_behavior(MissedTickBehavior::Delay);
            // A connection is checked as it opens, so the first check
            // comes one interval on.
            let mut recheck = interval_at(Instant::now() + recheck, recheck);
            recheck.set_missed_tick_behavior(MissedTickBehavior::Delay);
            loop {
                let read_files = tokio::select! {
                    Some(()) = woken.recv() => {
                        sleep(SETTLE).await;
                        while woken.try_recv().is_ok() {}
                        true
                    }
                    _ = poll.tick() => true,
                    _ = recheck.tick() => false,
                };
                let trust = trust.clone();
                // Each logs its own outcome.
                let _ = spawn_blocking(move || {
                    if read_files {
                        trust.reload();
                    } else {
                        trust.recheck();
                    }
                })
                .await;
            }
        });
        Watch { task }
    }
}

/// A watcher of every directory that holds a file of `trust`, which sends
/// on `wake` at each event. `None` when the platform gives no watcher.
fn watch_directories(trust: &PeerTrust, wake: mpsc::Sender<()>) -> Option<RecommendedWatcher> {
    let watcher = notify::recommended_watcher(move |event: notify::Result<Event>| {
        // Reads change nothing, and the reload's own reads are among them:
        // waking on those would read the files again and again.
        if matches!(
            event,
            Ok(Event {
                kind: EventKind::Access(_),
                ..
            })
        ) {
            return;
        }
        // A full channel already holds a wake.
        let _ = wake.try_send(());
    });
    let mut watcher = match watcher {
        Ok(watcher) => watcher,
        Err(error) => {
            warn!(%error, "no file events for the peer TLS files: they are read at the interval alone");
            return None;
        }
    };
    for directory in trust.files().directories() {
        if let Err(error) = watcher.watch(&directory, RecursiveMode::NonRecursive) {
            warn!(
                directory = %directory.display(),
                %error,
                "no file events for a directory of the peer TLS files: it is read at the interval alone"
            );
        }
    }
    Some(watcher)
}

#[cfg(test)]
#[path = "../tests/unit/watch/tests.rs"]
mod tests;
