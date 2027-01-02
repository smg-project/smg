use std::{
    future::pending,
    sync::{
        atomic::{fence, Ordering},
        Arc, Weak,
    },
    time::Instant,
};

use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    load::state::{LoadCursor, LoadReceiver, LoadSnapshot},
    registry::event::WorkerEvent,
};
use tokio::sync::{
    broadcast::{
        self,
        error::{RecvError, TryRecvError},
    },
    watch,
};

use crate::{
    engine::{
        records::{stated_rank, stated_ranks},
        view::WorkerId,
    },
    load::{load_report::ReportSample, SignalCells},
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

async fn next_event(
    events: Option<&mut broadcast::Receiver<WorkerEvent>>,
) -> Result<WorkerEvent, RecvError> {
    match events {
        Some(events) => events.recv().await,
        None => pending().await,
    }
}

pub(crate) type Publish = watch::Sender<Arc<LoadSnapshot>>;
pub(crate) struct LoadFeed(pub(crate) LoadReceiver, pub(crate) Option<Publish>);
impl From<LoadReceiver> for LoadFeed {
    fn from(rx: LoadReceiver) -> Self {
        Self(rx, None)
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
    channel: impl Into<LoadFeed>,
    mut stop: watch::Receiver<bool>,
) {
    let LoadFeed(mut channel, publish) = channel.into();
    let (mut told, mut gens) = (ToldLoads::default(), store.generations());
    let _ = *gens.borrow_and_update();
    let initial = Arc::clone(&channel.borrow_and_update());
    let mut retry = false;
    let send = |s: &Arc<LoadSnapshot>| {
        let t = Instant::now();
        store.deciding(|w| w.applied().preconvert_loads(s, t, Some(false), |_| {}));
        _ = publish.as_ref().map(|tx| tx.send_replace(Arc::clone(s)));
    };
    if !initial.is_empty() {
        store.deciding(|w| tell(w, &objects, &initial, Instant::now()));
        retry = !told.tell_keepers((&store, &objects, &gens), &initial, Vec::new(), false);
        send(&initial);
    }
    let mut newest = initial;
    let mut open = [true; 2];
    loop {
        tokio::select! {
            ok = channel.changed(), if open[0] => if ok.is_ok() {
                newest = Arc::clone(&channel.borrow_and_update());
                store.deciding(|w| tell(w, &objects, &newest, Instant::now()));
                retry = !told.tell_keepers((&store, &objects, &gens), &newest, Vec::new(), retry);
                send(&newest);
            } else {
                open[0] = false;
            },
            ok = gens.changed(), if open[1] => if ok.is_ok() {
                let _ = *gens.borrow_and_update();
                newest = Arc::clone(&channel.borrow_and_update());
                store.deciding(|w| tell(w, &objects, &newest, Instant::now()));
                retry = !told.tell_keepers((&store, &objects, &gens), &newest, Vec::new(), retry);
                send(&newest);
            } else {
                open[1] = false;
            },
            ev = next_event(told.events.as_mut()) => {
                let mut pending = Vec::new();
                let (full, changed) = told.apply_event(ev, &objects, &mut pending);
                if full || changed || !pending.is_empty() {
                    let fresh = channel.has_changed().unwrap_or(false);
                    if fresh {
                        newest = Arc::clone(&channel.borrow_and_update());
                        store.deciding(|w| tell(w, &objects, &newest, Instant::now()));
                    }
                    retry = !told.tell_keepers(
                        (&store, &objects, &gens),
                        &newest,
                        pending,
                        full || retry,
                    );
                    let _ = fresh.then(|| send(&newest));
                } else {
                    told.maybe_shrink();
                }
            }
            () = tokio::task::yield_now(), if retry => {
                #[cfg(test)]
                tests::before_retry(&store);
                retry = !told.tell_keepers((&store, &objects, &gens), &newest, Vec::new(), true);
            }
            _ = stop.wait_for(|stop| *stop) => break,
        }
    }
}

fn place_of(worker: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(worker).cast::<()>().addr()
}

struct Delivered {
    /// Keeps the allocation's address from reuse while this entry stands.
    _object: Weak<dyn Worker>,
    samples: Vec<ReportSample>,
    seen: u64,
}

#[derive(Default)]
struct ToldLoads {
    generation: u64,
    events: Option<broadcast::Receiver<WorkerEvent>>,
    delivered: FxHashMap<usize, Delivered>,
    copies_delivered: FxHashMap<usize, Delivered>,
    scan: u64,
    cursor: LoadCursor,
    cells: SignalCells,
}

type KeepCtx<'a> = (
    &'a MemoryStore,
    &'a Objects<Members>,
    &'a watch::Receiver<u64>,
);

impl ToldLoads {
    fn maybe_shrink(&mut self) {
        for map in [&mut self.delivered, &mut self.copies_delivered] {
            let len = map.len();
            if map.capacity() > len.saturating_mul(4).saturating_add(64) {
                map.shrink_to(len.saturating_mul(2));
            }
        }
    }

    /// Returns `(full_scan, membership_changed)`.
    fn apply_event(
        &mut self,
        ev: Result<WorkerEvent, RecvError>,
        objects: &Objects<Members>,
        pending: &mut Vec<Arc<dyn Worker>>,
    ) -> (bool, bool) {
        match ev {
            Ok(WorkerEvent::Registered { worker, .. }) => {
                pending.push(worker);
                (false, true)
            }
            Ok(WorkerEvent::Replaced { old, new, .. }) => {
                self.delivered.remove(&place_of(&old));
                self.copies_delivered.remove(&place_of(&old));
                pending.push(new);
                (false, true)
            }
            Ok(WorkerEvent::Removed { worker, .. }) => {
                self.delivered.remove(&place_of(&worker));
                self.copies_delivered.remove(&place_of(&worker));
                (false, true)
            }
            Ok(WorkerEvent::StatusChanged { .. }) => (false, false),
            Err(RecvError::Lagged(_)) => {
                self.events = Some(objects.registry().subscribe_events());
                (true, true)
            }
            Err(RecvError::Closed) => {
                self.events = None;
                (false, false)
            }
        }
    }

    fn drain_events(
        &mut self,
        objects: &Objects<Members>,
        pending: &mut Vec<Arc<dyn Worker>>,
    ) -> bool {
        for _ in 0..self.events.as_ref().map_or(0, broadcast::Receiver::len) {
            let ev = match self.events.as_mut().map(broadcast::Receiver::try_recv) {
                Some(Ok(ev)) => Ok(ev),
                None | Some(Err(TryRecvError::Empty)) => break,
                Some(Err(TryRecvError::Lagged(n))) => Err(RecvError::Lagged(n)),
                Some(Err(TryRecvError::Closed)) => Err(RecvError::Closed),
            };
            if self.apply_event(ev, objects, pending).0 {
                return true;
            }
        }
        false
    }

    fn deliver_one(
        (store, world, objects): (&MemoryStore, &StoreSnapshot, &Objects<Members>),
        (delivered, cells): (&mut FxHashMap<usize, Delivered>, &mut SignalCells),
        worker: &Arc<dyn Worker>,
        newest: &LoadSnapshot,
        seen: Option<u64>,
    ) -> Deliver {
        let Some(standing) = objects.row_standing_revision(worker) else {
            return Deliver::Ok;
        };
        let (id, revision) = (standing.row, standing.revision);
        #[cfg(test)]
        tests::before_tell_load(id);
        let (generation, place, mut stale_gen) =
            (world.spec().generation(), place_of(worker), false);
        let still_live = |revisions: &FxHashMap<WorkerId, u64>| {
            let live = store.with_snapshot(|cur| {
                stale_gen =
                    !world.front().still_in_force() || cur.spec().generation() != generation;
                !stale_gen && cur.lists(id)
            });
            live && revisions.get(&id).copied() == Some(revision)
                && objects.row_standing_revision(worker) == Some(standing)
        };
        let mut fresh = Vec::new();
        let samples = match delivered.get_mut(&place) {
            Some(entry) => {
                entry.seen = seen.unwrap_or(entry.seen);
                &mut entry.samples
            }
            None => &mut fresh,
        };
        let ok = world
            .front()
            .tell_load((id, worker, newest), (samples, cells), still_live);
        if !ok {
            delivered.remove(&place);
            return if stale_gen {
                Deliver::StaleGen
            } else {
                Deliver::Retry
            };
        }
        if !fresh.is_empty() {
            let entry = Delivered {
                _object: Arc::downgrade(worker),
                samples: fresh,
                seen: seen.unwrap_or(0),
            };
            delivered.insert(place, entry);
        }
        Deliver::Ok
    }

    fn deliver_worker(
        &mut self,
        (store, world, objects): (&MemoryStore, &StoreSnapshot, &Objects<Members>),
        worker: &Arc<dyn Worker>,
        newest: &LoadSnapshot,
        seen: Option<u64>,
    ) -> Deliver {
        let mut out = Deliver::Ok;
        let live = world.spec().engine().keeps_loads().then_some(world);
        let copies = world.copies_world().filter(|c| c.applied().keeps_loads());
        for (w, map) in [
            (live, &mut self.delivered),
            (copies, &mut self.copies_delivered),
        ] {
            let Some(w) = w else { continue };
            let (ctx, dst) = ((store, w, objects), (map, &mut self.cells));
            match Self::deliver_one(ctx, dst, worker, newest, seen) {
                Deliver::Ok => {}
                Deliver::StaleGen => return Deliver::StaleGen,
                Deliver::Retry => out = Deliver::Retry,
            }
        }
        out
    }

    /// Returns `false` when a concurrent worker-list write prevented keeping the snapshot and
    /// the caller should yield and retry with a full scan.
    fn tell_keepers(
        &mut self,
        (store, objects, gens): KeepCtx<'_>,
        newest: &Arc<LoadSnapshot>,
        mut pending: Vec<Arc<dyn Worker>>,
        mut full_scan: bool,
    ) -> bool {
        store.deciding(|world| {
            if !world.applied().keeps_loads() {
                if self.generation != 0 {
                    *self = Self::default();
                }
                return true;
            }
            let generation = world.spec().generation();
            // Wait until `MemoryStore::apply_at` finishes `tell_built_new` and publishes `generation`.
            if *gens.borrow() < generation {
                #[cfg(test)]
                tests::deferred_for_gen(store);
                return true;
            }
            if self.generation != generation {
                // Subscribe before scanning so a change during the scan arrives on `events`.
                *self = Self {
                    generation,
                    events: Some(objects.registry().subscribe_events()),
                    ..Self::default()
                };
                full_scan = true;
            }
            let (ctx, cursor) = ((store, world, objects), newest.cursor());
            for _ in 0..8 {
                let rev_before = objects.list_revision();
                if rev_before & 1 != 0 {
                    return false;
                }
                #[cfg(test)]
                tests::before_drain_events(store);
                full_scan |= self.drain_events(objects, &mut pending);
                let mut needs_retry = false;
                if let Some(changed) = (!full_scan)
                    .then(|| newest.changed_since(self.cursor))
                    .flatten()
                {
                    let changed = changed.filter_map(|url| objects.registry().get_by_url(url));
                    for worker in pending.drain(..).chain(changed) {
                        match self.deliver_worker(ctx, &worker, newest, None) {
                            Deliver::Ok => {}
                            Deliver::StaleGen => return true,
                            Deliver::Retry => needs_retry = true,
                        }
                    }
                } else {
                    self.scan = self.scan.wrapping_add(1);
                    let stamp = self.scan;
                    for worker in objects.registry().get_all() {
                        match self.deliver_worker(ctx, &worker, newest, Some(stamp)) {
                            Deliver::Ok => {}
                            Deliver::StaleGen => return true,
                            Deliver::Retry => needs_retry = true,
                        }
                    }
                    self.delivered.retain(|_, d| d.seen == stamp);
                    self.copies_delivered.retain(|_, d| d.seen == stamp);
                    pending.clear();
                }
                if needs_retry {
                    return false;
                }
                fence(Ordering::SeqCst);
                if objects.list_revision() == rev_before {
                    self.maybe_shrink();
                    self.cursor = cursor;
                    let app = world.applied();
                    app.preconvert_loads(newest, Instant::now(), Some(true), |c| {
                        if let Some(w) = if c { world.copies_world() } else { Some(world) } {
                            #[cfg(test)]
                            tests::before_keep_loads(store, w, newest, c);
                            w.front().keep_loads_if_reads(newest, rev_before);
                        }
                    });
                    return true;
                }
                full_scan = true;
            }
            false
        })
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Deliver {
    Ok,
    StaleGen,
    Retry,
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
    let mirror = picked.is_mirror();
    let dispatch = |s: &StoreSnapshot| {
        if let Some(w) = if mirror { s.copies_world() } else { Some(s) } {
            record(w);
        }
    };
    if world.front().still_in_force() {
        dispatch(world);
    } else {
        store.with_snapshot(dispatch);
    }
}

pub(crate) fn tell(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    newest: &Arc<LoadSnapshot>,
    now: Instant,
) {
    world.applied().reported(newest, now);
    world.each_world(|w| tell_ended(w, objects, newest));
}

fn tell_ended(world: &StoreSnapshot, objects: &Objects<Members>, newest: &Arc<LoadSnapshot>) {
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
