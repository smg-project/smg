use std::{sync::Arc, time::Instant};

use smg_worker::{
    identity::basic::Worker,
    load::state::{LoadReceiver, LoadSample, LoadSnapshot},
};
use tokio::sync::watch;

use crate::{
    engine::records::{stated_rank, stated_ranks},
    store::{LeaseState, MemoryStore, Sides, StoreSnapshot},
    tracking::lease::{Outcome, Side, TransportClass},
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
    let min = stated_ranks(&worker.metadata().spec);
    if !report.lists_every_rank() || n != report.loads.len() || n < min {
        return 0;
    }
    world.micros(oldest.unwrap_or(at))
}

pub(crate) fn completed(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    found: &Sides,
    outcome: &Outcome,
) {
    let Some((lease, LeaseState::Dispatched { at })) = found.side(outcome.side) else {
        return;
    };
    let picked = match (outcome.side, found.decode) {
        (Side::Decode, Some(d)) => d.picked,
        (Side::Single, None) if lease.side == Side::Single => found.record.picked,
        _ => return,
    };
    let skip = outcome.class != TransportClass::Ok || lease.booked != outcome.served;
    if skip || picked.untaken() || picked.restored() {
        return;
    }
    let rank = found.target_of(outcome.side, lease.target_index);
    let rank = rank.unwrap_or((lease.booked, 0));
    // The end is dated from the side's issue, not the `Dispatched` receipt: `duration_micros`
    // runs from the gateway's dispatch, so the date is never past the real end. A restored
    // record's issue is its restore, which is why `restored()` skips it above.
    let span = picked.issued_after() + u64::from(outcome.duration_micros);
    let record = |w: &StoreSnapshot| {
        let mut counts = w.spec().engine().counting_ended().peekable();
        if counts.peek().is_none() {
            return;
        }
        let ended = w.micros(found.record.issued_at).saturating_add(span);
        let last = objects.last_loads.load();
        let obj = last.as_deref().and_then(|_| objects.object_of(rank.0));
        let row = last.as_deref().zip(obj.as_deref()).and_then(|(loads, o)| {
            let (s, at) = (loads.scored_for(o)?.0, loads.published_at_for(o)?);
            (stated_rank(&o.metadata().spec) == rank.1).then_some((o, s, at))
        });
        let latest = row.map(|(_, s, at)| (s.publication, w.micros(at)));
        let mut c = None;
        let mut f = || *c.get_or_insert_with(|| row.map_or(0, |(o, s, _)| sample_at(w, o, s)));
        for (count, delay) in counts {
            count.completed(rank, (w.micros(at), ended), delay, latest, &mut f);
        }
    };
    if world.front().still_in_force() {
        record(world);
    } else {
        store.with_snapshot(record);
    }
}

pub(crate) fn tell(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    newest: &Arc<LoadSnapshot>,
    now: Instant,
) {
    world.applied().reported(newest, now);
    objects.last_loads.store(Some(Arc::clone(newest)));
    if world.spec().engine().counting_ended().next().is_none() {
        return;
    }
    objects.each_object(|id, w| {
        if let (Some((s, _)), Some(at)) = (newest.scored_for(w), newest.published_at_for(w)) {
            let (rank, told) = ((id, stated_rank(&w.metadata().spec)), world.micros(at));
            let mut cached = None;
            let mut sampled = || *cached.get_or_insert_with(|| sample_at(world, w, s));
            for (count, delay) in world.spec().engine().counting_ended() {
                count.reported(rank, s.publication, &mut sampled, delay, told);
            }
        }
    });
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_loads/tests.rs"]
pub(super) mod tests;
