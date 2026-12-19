//! Each deciding thread starts with a receiver on the same load monitor channel as
//! [`tell_engine`]. Read the latest snapshot once per frame without waiting for a poll.
//! See [`FrameRequest::reading`](super::frame_request::FrameRequest::reading) for when to use it.

use std::{sync::Arc, time::Instant};

use rustc_hash::FxHashMap;
use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
use tokio::sync::watch;

use crate::{
    load::load_report::report_samples,
    store::MemoryStore,
    tracking::rank_credit::RankCredit,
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
    objects: Option<Arc<Objects<Members>>>,
    mut channel: LoadReceiver,
    mut stop: watch::Receiver<bool>,
) {
    let (mut told, mut round) = (FxHashMap::<_, (u64, Vec<_>)>::default(), 0u64);
    loop {
        tokio::select! {
            Ok(()) = channel.changed() => {
                let newest = Arc::clone(&channel.borrow_and_update());
                round = round.wrapping_add(1);
                store.deciding(|world| {
                    world.applied().reported(&newest, Instant::now());
                    let e = world.spec().engine();
                    let Some(objs) = objects.as_ref().filter(|_| e.completion_credits != 0) else { return; };
                    objs.each_rank(|id, dp, url| {
                        let Some((r, at)) = newest.report(url) else { return; };
                        let ent = told.entry((id, dp)).or_default();
                        ent.0 = round;
                        if report_samples(r, at, &mut ent.1) {
                            e.on_tracked_rank((id, dp), RankCredit::reset_completed);
                        }
                    });
                    told.retain(|_, (r, _)| *r == round);
                });
            }
            _ = stop.wait_for(|stop| *stop) => break,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_loads/tests.rs"]
pub(super) mod tests;
