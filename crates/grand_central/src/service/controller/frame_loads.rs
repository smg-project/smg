use std::{sync::Arc, time::Instant};

use smg_worker::{
    identity::basic::Worker,
    load::state::{LoadReceiver, LoadSample, LoadSnapshot},
};
use tokio::sync::watch;

use crate::{
    engine::{
        records::{stated_rank, stated_ranks},
        view::WorkerId,
    },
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

fn sample_at(world: &StoreSnapshot, worker: &dyn Worker, sample: LoadSample<'_>) -> u64 {
    let (report, at) = (sample.load, sample.sampled_at);
    let (n, oldest) = report.current_ranks().fold((0usize, None), |(n, lo), r| {
        let t = r.sampled_at.unwrap_or(at);
        (n + 1, Some(lo.map_or(t, |p: Instant| p.min(t))))
    });
    let min_ranks = stated_ranks(&worker.metadata().spec);
    if !report.lists_every_rank() || n != report.loads.len() || n < min_ranks {
        return 0;
    }
    world.micros(oldest.unwrap_or(at))
}

pub(crate) fn seed_rank(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    (id, rank): (WorkerId, u16),
) -> Option<(u64, u64, u64)> {
    let last = objects.last_loads.load();
    let (loads, told) = last.as_deref()?;
    let w = objects.object_of(id)?;
    let (s, _) = loads.scored_for(&*w)?;
    (stated_rank(&w.metadata().spec) == rank)
        .then(|| (s.publication, sample_at(world, &*w, s), world.micros(*told)))
}

pub(crate) fn tell(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    newest: &Arc<LoadSnapshot>,
    now: Instant,
) {
    world.applied().reported(newest, now);
    let last = Arc::new((Arc::clone(newest), now));
    objects.last_loads.store(Some(last));
    let counts = || world.spec().engine().counting_ended();
    if counts().next().is_none() {
        return;
    }
    let told = world.micros(now);
    objects.each_object(|id, worker| {
        if let Some((s, _)) = newest.scored_for(worker) {
            let rank = (id, stated_rank(&worker.metadata().spec));
            let mut cached = None;
            let mut at = || *cached.get_or_insert_with(|| sample_at(world, worker, s));
            for (count, delay) in counts() {
                count.reported(rank, s.publication, &mut at, delay, told);
            }
        }
    });
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_loads/tests.rs"]
pub(super) mod tests;
