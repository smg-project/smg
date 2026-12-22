use std::{
    ptr,
    sync::{Arc, Weak},
    time::Instant,
};

use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    load::state::{LoadCursor, LoadReceiver, LoadSnapshot},
};
use tokio::sync::watch;

use crate::{
    engine::{
        in_process::Joined,
        records::{stated_rank, stated_ranks},
        view::WorkerId,
    },
    load::SignalCells,
    stages::Lifecycle,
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
/// lets active admission load limits reassess workers, and stages declaring
/// [`Lifecycle::keeps_loads`] hear each worker's new report before decisions read the snapshot.
/// Keep the task until `stop`, even on followers or after the monitor exits.
pub(crate) async fn tell_engine(
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    mut channel: LoadReceiver,
    mut stop: watch::Receiver<bool>,
) {
    let mut told = ToldLoads::default();
    let (mut gens, mut members) = (store.generations(), objects.member_changes());
    let (_, _) = (*gens.borrow_and_update(), *members.borrow_and_update());
    let initial = Arc::clone(&channel.borrow_and_update());
    if !initial.is_empty() {
        store.deciding(|w| told.tell_all(w, &objects, &initial, Instant::now(), &mut members));
    }
    let mut open = [true; 3];
    loop {
        let keeps = store.with_snapshot(|w| w.spec().engine().keeps_loads());
        tokio::select! {
            ok = channel.changed(), if open[0] => {
                if ok.is_ok() {
                    let newest = Arc::clone(&channel.borrow_and_update());
                    store.deciding(|w| {
                        told.tell_all(w, &objects, &newest, Instant::now(), &mut members);
                    });
                } else {
                    open[0] = false;
                }
            }
            ok = gens.changed(), if open[1] => {
                if ok.is_ok() {
                    let _ = *gens.borrow_and_update();
                    let newest = Arc::clone(&channel.borrow());
                    store.deciding(|w| told.tell_keepers(w, &objects, &newest, &mut members));
                } else {
                    open[1] = false;
                }
            }
            ok = members.changed(), if keeps && open[2] => {
                if ok.is_ok() {
                    let newest = Arc::clone(&channel.borrow());
                    store.deciding(|w| told.tell_keepers(w, &objects, &newest, &mut members));
                } else {
                    open[2] = false;
                }
            }
            _ = stop.wait_for(|stop| *stop) => break,
        }
    }
}

struct ToldWorker {
    object: Weak<dyn Worker>,
    joined: Joined,
    seen: u64,
}

#[derive(Default)]
struct ToldLoads {
    generation: u64,
    members_version: u64,
    scan: u64,
    workers: FxHashMap<WorkerId, ToldWorker>,
    by_address: FxHashMap<Box<str>, Vec<WorkerId>>,
    untold: Vec<WorkerId>,
    cursor: LoadCursor,
    cells: SignalCells,
}

impl ToldLoads {
    fn unindex(by_address: &mut FxHashMap<Box<str>, Vec<WorkerId>>, addr: &str, id: WorkerId) {
        if let Some(ids) = by_address.get_mut(addr) {
            ids.retain(|&stored| stored != id);
            if ids.is_empty() {
                by_address.remove(addr);
            }
        }
    }

    fn sync_members(&mut self, objects: &Objects<Members>, track_untold: bool) {
        self.scan = self.scan.wrapping_add(1);
        let stamp = self.scan;
        self.members_version = objects.each_member_at(|id, worker| {
            if let Some(existing) = self.workers.get_mut(&id) {
                if ptr::addr_eq(existing.object.as_ptr(), Arc::as_ptr(worker)) {
                    existing.seen = stamp;
                    return;
                }
                Self::unindex(&mut self.by_address, &existing.joined.address, id);
            }
            let joined = Joined::of(worker.as_ref());
            self.by_address
                .entry(joined.address.clone())
                .or_default()
                .push(id);
            let object = Arc::downgrade(worker);
            self.workers.insert(
                id,
                ToldWorker {
                    object,
                    joined,
                    seen: stamp,
                },
            );
            if track_untold {
                self.untold.push(id);
            }
        });
        self.workers.retain(|&id, w| {
            if w.seen != stamp {
                Self::unindex(&mut self.by_address, &w.joined.address, id);
            }
            w.seen == stamp
        });
        if self.workers.capacity() > self.workers.len().saturating_mul(4).saturating_add(64) {
            self.workers.shrink_to(self.workers.len().saturating_mul(2));
            self.by_address
                .shrink_to(self.by_address.len().saturating_mul(2));
        }
    }

    fn tell_all(
        &mut self,
        world: &StoreSnapshot,
        objects: &Objects<Members>,
        newest: &Arc<LoadSnapshot>,
        now: Instant,
        members: &mut watch::Receiver<u64>,
    ) {
        tell(world, objects, newest, now);
        self.tell_keepers(world, objects, newest, members);
    }

    fn tell_keepers(
        &mut self,
        world: &StoreSnapshot,
        objects: &Objects<Members>,
        newest: &Arc<LoadSnapshot>,
        members: &mut watch::Receiver<u64>,
    ) {
        if !world.spec().engine().keeps_loads() {
            if self.generation != 0 {
                let _ = *members.borrow_and_update();
                *self = Self::default();
            }
            return;
        }
        let generation = world.spec().generation();
        if self.generation != generation {
            *self = Self {
                generation,
                ..Self::default()
            };
        }
        if *members.borrow() != self.members_version {
            let _ = *members.borrow_and_update();
            self.sync_members(objects, self.cursor != LoadCursor::default());
        }
        let (front, cursor) = (world.front(), newest.cursor());
        if let Some(changed) = newest.changed_since(self.cursor) {
            let ids = self.untold.drain(..).chain(changed.flat_map(|url| {
                self.by_address
                    .get(url)
                    .into_iter()
                    .flat_map(|ids| ids.iter().copied())
            }));
            for id in ids {
                if let Some(w) = self.workers.get(&id) {
                    front.tell_load(id, &w.joined, newest, &mut self.cells);
                }
            }
        } else {
            self.untold.clear();
            for (&id, w) in &self.workers {
                front.tell_load(id, &w.joined, newest, &mut self.cells);
            }
        }
        self.cursor = cursor;
        front.keep_loads_if_reads(newest);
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
        let row = objects.object_of(rank.0).and_then(|o| {
            let (p, at, c) = loads.borrow().scored_coverage_for(o.as_ref())?;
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
