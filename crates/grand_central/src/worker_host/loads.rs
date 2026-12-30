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

    /// Fixed for an object's life (a new reach lays a new object), so exclusion strands no report
    /// or verdict.
    fn polls(&self, worker: &dyn Worker) -> bool {
        self.objects.dials(worker)
    }
}

/// A load monitor over the worker objects `objects` that polls every `every`, made stopped.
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
