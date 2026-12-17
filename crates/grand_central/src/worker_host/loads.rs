//! Worker load snapshots for decisions over the host's lists.

use std::{sync::Arc, time::Duration};

use smg_worker::{
    identity::basic::Worker,
    load::monitor::{LoadConsumer, OverloadWriter, WorkerMonitor, LEAST_POLL_INTERVAL},
    registry::Generation,
};

use super::Objects;

struct SnapshotReaders<G> {
    objects: Arc<Objects<G>>,
    write: Option<Box<dyn OverloadWriter>>,
}

impl<G: Generation> LoadConsumer for SnapshotReaders<G> {
    fn needs_loads(&self) -> bool {
        true
    }

    /// Engine stages account for dispatches and request ends themselves.
    fn reconcile_in_flight(&self, _worker: &dyn Worker) {}

    fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
        self.write.as_deref()
    }

    /// With `Objects::with_host_local_unchecked`, skip rows reachable only by one gateway.
    /// Reach is fixed for this object, so exclusion leaves no monitor report or verdict.
    fn polls(&self, worker: &dyn Worker) -> bool {
        self.objects.dials(worker)
    }
}

/// The load monitor, initially stopped. Give decisions its [`WorkerMonitor::subscribe`] snapshot.
/// - Call [`WorkerMonitor::start_event_loop`] when decisions need it. Otherwise await
///   [`WorkerMonitor::stop`]. Stop awaits tasks it still owns, then clears the snapshot and
///   overload flags. Replaced loops may finish later, but reset rejects old fetches.
///   Readers stay subscribed across restarts. A stopped monitor still accepts pushes.
/// - Polls can outlive the host's handle. Monitor drop aborts tasks without waiting or resetting
///   the sink. The channel closes but readers keep the last snapshot.
///   Verdicts stand until `clear_all_overload_flags` or reset on start. A new monitor starts empty.
/// - Every group polls dialable `Ready` workers. Use `every` by default, or 1 s if `every` is
///   under 100 ms. Skip workers whose stream pushed within the interval on every pushing rank.
///   Reports feed engine gauges. The sink applies each object's thresholds and writes its
///   verdict on the object without writing to the store.
pub fn load_monitor<G: Generation>(
    objects: &Arc<Objects<G>>,
    every: Duration,
) -> Arc<WorkerMonitor<G>> {
    monitor_with_writer(objects, every, None)
}

pub(crate) fn monitor_with_writer<G: Generation>(
    objects: &Arc<Objects<G>>,
    every: Duration,
    write: Option<Box<dyn OverloadWriter>>,
) -> Arc<WorkerMonitor<G>> {
    let monitor = WorkerMonitor::new(
        Arc::clone(objects.registry()),
        Arc::new(SnapshotReaders {
            objects: Arc::clone(objects),
            write,
        }),
        every.as_secs(),
        // Metrics force no polls here. Group polling is independent of demand.
        false,
        false,
    );
    // The constructor takes whole seconds and substitutes one for zero. Restore valid
    // fractional intervals before sharing the monitor.
    Arc::new(if every < LEAST_POLL_INTERVAL {
        monitor
    } else {
        monitor.with_interval(every)
    })
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/loads/tests.rs"]
mod tests;
