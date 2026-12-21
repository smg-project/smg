use std::{sync::Arc, time::Instant};

use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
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

fn sample_at(w: &StoreSnapshot, min: usize, c: Option<(usize, Instant)>) -> u64 {
    c.filter(|&(n, _)| n >= min).map_or(0, |(_, t)| w.micros(t))
}

pub(crate) fn completed(
    store: &MemoryStore,
    world: &StoreSnapshot,
    (objects, loads): (&Objects<Members>, &LoadReceiver),
    (found, outcome): (&Sides, &Outcome),
) {
    let Some((lease, LeaseState::Dispatched { at })) = found.side(outcome.side) else {
        return;
    };
    let picked = match (outcome.side, found.decode) {
        (Side::Decode, Some(d)) => d.picked,
        (Side::Single | Side::Decode, None) if lease.side == Side::Single => found.record.picked,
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
        let snap = Arc::clone(&loads.borrow());
        let row = objects.object_of(rank.0).and_then(|o| {
            let (p, at, c) = snap.scored_coverage_for(o.as_ref())?;
            let spec = &o.metadata().spec;
            (stated_rank(spec) == rank.1)
                .then(|| ((p, w.micros(at)), sample_at(w, stated_ranks(spec), c)))
        });
        let g = w.spec().generation();
        let (latest, s) = row.map_or((None, 0), |(l, s)| (Some(l), s));
        for (count, delay) in counts {
            count.completed(rank, (w.micros(at), ended), (g, delay), latest, || s);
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
    if world.spec().engine().counting_ended().next().is_none() {
        return;
    }
    let g = world.spec().generation();
    objects.each_object(|id, w| {
        if let Some((p, at, c)) = newest.scored_coverage_for(w) {
            let spec = &w.metadata().spec;
            let rank = (id, stated_rank(spec));
            let s = sample_at(world, stated_ranks(spec), c);
            for (count, delay) in world.spec().engine().counting_ended() {
                count.reported(rank, p, || s, (g, delay), world.micros(at));
            }
        }
    });
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_loads/tests.rs"]
pub(super) mod tests;
