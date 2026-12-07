//! The load reports a deciding thread gives its frames' requests, and the
//! ones the store's engine is told.
//!
//! The replica's load monitor publishes its workers' reports as one snapshot
//! on one channel ([`LoadMonitor::loads`](super::workers::worker_objects::LoadMonitor::loads)).
//! Every deciding thread holds that channel from its start and keeps the
//! newest snapshot at hand ([`FrameLoads`]). A frame's request is given it
//! ([`FrameRequest::reading`](super::frame_request::FrameRequest::reading)),
//! so its decision reads the reports the monitor last published and waits
//! for no poll.
//!
//! One task of the serve holds the channel too ([`tell_engine`]). It tells
//! the store's engine each publication, so the load limits of an admission that
//! is on restate each worker by its new report.

use std::{sync::Arc, time::Instant};

use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
use tokio::sync::watch;

use crate::store::MemoryStore;

/// The newest snapshot of the replica's load monitor, as one deciding
/// thread holds it between its frames.
///
/// A read looks at the channel's count of publications, and takes the
/// snapshot again only behind a publication. A monitor that is gone leaves
/// its last snapshot standing here.
#[derive(Debug)]
pub(crate) struct FrameLoads {
    channel: LoadReceiver,
    newest: Arc<LoadSnapshot>,
}

impl FrameLoads {
    /// The thread's hold of `channel`, with the snapshot that stands on it.
    pub(crate) fn of(mut channel: LoadReceiver) -> Self {
        let newest = Arc::clone(&channel.borrow_and_update());
        Self { channel, newest }
    }

    /// The newest snapshot the monitor published.
    pub(crate) fn newest(&mut self) -> &Arc<LoadSnapshot> {
        match self.channel.has_changed() {
            Ok(false) => {}
            // A publication, or a monitor that is gone: the channel says
            // nothing of a last publication then, so its snapshot is read.
            Ok(true) | Err(_) => {
                self.newest = Arc::clone(&self.channel.borrow_and_update());
            }
        }
        &self.newest
    }
}

/// Tells the engine of `store` each publication on `channel`, until
/// `stop`. The load limits of an admission that is on read the snapshot
/// ([`Applied::reported`](crate::store::applied::Applied::reported)), and
/// restate each worker whose report is new in it. That engine runs no
/// task of its own, which reads its host's channel in a gateway's
/// process, so the serve runs this one. A replica runs it whether it
/// leads or not: its monitor publishes while it leads. A monitor that is
/// gone publishes no more, and the task then waits for its stop.
pub(crate) async fn tell_engine(
    store: Arc<MemoryStore>,
    mut channel: LoadReceiver,
    mut stop: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            Ok(()) = channel.changed() => {
                let newest = Arc::clone(&channel.borrow_and_update());
                store.deciding(|world| world.applied().reported(&newest, Instant::now()));
            }
            _ = stop.wait_for(|stop| *stop) => break,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_loads/tests.rs"]
pub(super) mod tests;
