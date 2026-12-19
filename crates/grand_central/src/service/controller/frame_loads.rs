//! Each deciding thread starts with a receiver on the same load monitor channel as
//! [`tell_engine`]. Read the latest snapshot once per frame without waiting for a poll.
//! See [`FrameRequest::reading`](super::frame_request::FrameRequest::reading) for when to use it.

use std::{sync::Arc, time::Instant};

use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
use tokio::sync::watch;

use crate::{
    engine::{records::stated_report, view::Role},
    store::MemoryStore,
    worker_host::{Members, Objects},
};

/// Reuse the thread's snapshot while the channel is open and unchanged.
/// After closure, reads still return the last published snapshot.
#[derive(Debug)]
pub(crate) struct FrameLoads {
    channel: LoadReceiver,
    newest: Arc<LoadSnapshot>,
}

impl FrameLoads {
    pub(crate) fn of(mut channel: LoadReceiver) -> Self {
        let newest = Arc::clone(&channel.borrow_and_update());
        Self { channel, newest }
    }

    pub(crate) fn newest(&mut self) -> &Arc<LoadSnapshot> {
        match self.channel.has_changed() {
            Ok(false) => {}
            // Closure can hide a final publication from `has_changed`.
            Ok(true) | Err(_) => {
                self.newest = Arc::clone(&self.channel.borrow_and_update());
            }
        }
        &self.newest
    }
}

/// Run one task per replica because the controller's engine lacks the gateway's channel reader.
/// On each observed change, [`Applied::reported`](crate::store::applied::Applied::reported)
/// lets active admission load limits reassess workers with new reports in the latest snapshot.
/// The monitor publishes while the replica leads. Keep the task until `stop`, even on
/// followers or after the monitor exits.
/// A count that tracks completions is told each report of the workers `objects` holds.
pub(crate) async fn tell_engine(
    store: Arc<MemoryStore>,
    objects: Option<Arc<Objects<Members>>>,
    mut channel: LoadReceiver,
    mut stop: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            Ok(()) = channel.changed() => {
                let newest = Arc::clone(&channel.borrow_and_update());
                store.deciding(|world| {
                    world.applied().reported(&newest, Instant::now());
                    let (engine, front) = (world.spec().engine(), world.front());
                    if let (Some(objects), true) = (&objects, engine.tracks_completions()) {
                        // A decision that reads the snapshot first moves a count by its read.
                        objects.each_rank(|id, rank, url| {
                            if let Some((report, at)) = newest.report(url) {
                                let sampled = stated_report(report, at, Role::Single, front.clock());
                                engine.rank_reported((id, rank), sampled.1);
                            }
                        });
                    }
                });
            }
            _ = stop.wait_for(|stop| *stop) => break,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_loads/tests.rs"]
pub(super) mod tests;
