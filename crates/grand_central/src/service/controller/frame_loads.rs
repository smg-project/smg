//! Each deciding thread starts with a receiver on the same load monitor channel as
//! [`tell_engine`]. Read the latest snapshot once per frame without waiting for a poll.
//! See [`FrameRequest::reading`](super::frame_request::FrameRequest::reading) for when to use it.

use std::{sync::Arc, time::Instant};

use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
use tokio::sync::watch;

use crate::{
    engine::{records::stated_rank, view::Role},
    load::load_report::sampled_row,
    store::{MemoryStore, StoreSnapshot},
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
pub(crate) async fn tell_engine(
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    mut channel: LoadReceiver,
    mut stop: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            Ok(()) = channel.changed() => {
                let newest = Arc::clone(&channel.borrow_and_update());
                store.deciding(|world| tell(world, &objects, &newest, Instant::now()));
            }
            _ = stop.wait_for(|stop| *stop) => break,
        }
    }
}

/// One snapshot's telling: a count of ended requests is told the report a decision scores of
/// each worker object. A row moves on to a later publication alone: one told again is no change.
pub(crate) fn tell(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    newest: &Arc<LoadSnapshot>,
    now: Instant,
) {
    world.applied().reported(newest, now);
    let counts = || world.spec().engine().counting_ended();
    if counts().next().is_none() {
        return;
    }
    let told = world.micros(now);
    objects.each_object(|id, worker| {
        let Some((sample, _)) = newest.scored_for(worker) else {
            return;
        };
        let (report, at) = (sample.load, sample.sampled_at);
        let oldest = || sampled_row(report, Role::Single, at, report.source.into()).1;
        let rank = (id, stated_rank(&worker.metadata().spec));
        for count in counts() {
            count.reported(rank, sample.publication, || world.micros(oldest()), told);
        }
    });
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_loads/tests.rs"]
pub(super) mod tests;
