use std::{
    cell::RefCell,
    fmt,
    future::pending,
    mem, ptr,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, OnceLock, Weak,
    },
    time::Instant,
};

use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::{
    identity::basic::Worker,
    load::state::LoadCursor,
    registry::{
        event::WorkerEvent, worker_model_ids, Generation, WorkerId as ObjectId, WorkerRegistry,
    },
    runtime::WorkerRuntime,
};
use tokio::sync::broadcast::{
    error::{RecvError, TryRecvError},
    Receiver,
};

use super::InProcess;
use crate::{
    engine::{
        decision::MAX_TARGETS,
        records::{stated_rank, stated_ranks, stated_role, worker_id},
        view::{FixedFacts, Role, WorkerId},
    },
    load::load_report::ReportSample,
    stages::Lifecycle,
    tracking::lease::{LeaseId, Membership},
};

/// The engine's task calls all three, so a blocking call delays upkeep and load snapshots.
/// [`InProcess::apply`] calls the last two on its caller's thread under `telling`: neither may call
/// [`InProcess::forget`], [`InProcess::joined`] or [`InProcess::apply`]. A host that wraps each
/// worker anew must hand on [`Worker::runtime_state`], else a whole read takes it for a new worker.
pub trait Members: Send + Sync {
    /// A subscription to the registry's events from this call on.
    fn events(&self) -> Receiver<WorkerEvent>;

    /// Every worker in the registry, whatever its status, with the registry's own id of it.
    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)>;

    /// Asked on the engine's task after the registry's write, so the object may have been replaced
    /// since.
    fn facts_of(&self, _worker: &Arc<dyn Worker>) -> FixedFacts {
        FixedFacts::default()
    }
}

impl<G: Generation> Members for WorkerRegistry<G> {
    fn events(&self) -> Receiver<WorkerEvent> {
        self.subscribe_events()
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        self.get_all_with_ids()
    }
}

enum Bound {
    Ambiguous,
    Registry(Weak<dyn Worker>),
    Picked(Weak<dyn Worker>),
}

pub(super) enum LeaseWorker {
    Unknown,
    Bound(Option<Arc<dyn Worker>>),
}

#[derive(Default)]
pub(super) struct LeaseWorkers {
    len: u8,
    targets: [(WorkerId, Option<Weak<dyn Worker>>); MAX_TARGETS],
}

impl LeaseWorkers {
    pub(super) fn push(&mut self, id: WorkerId, worker: Option<Weak<dyn Worker>>) {
        let at = usize::from(self.len);
        if at < MAX_TARGETS {
            self.targets[at] = (id, worker);
            self.len += 1;
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn worker_at(&self, index: u8, id: WorkerId) -> Option<Arc<dyn Worker>> {
        let at = usize::from(index);
        if at >= usize::from(self.len) {
            return None;
        }
        let (wid, weak) = self.targets.get(at)?;
        (*wid == id).then(|| weak.as_ref()?.upgrade()).flatten()
    }
}

struct LeaseEntry {
    due: Instant,
    dispatched: bool,
    workers: LeaseWorkers,
}

pub(super) struct Handed(
    OnceLock<Arc<dyn Members>>,
    AtomicBool,
    RwLock<FxHashMap<WorkerId, Bound>>,
    AtomicU64,
    AtomicUsize,
    Mutex<FxHashMap<LeaseId, LeaseEntry>>,
);

impl Default for Handed {
    fn default() -> Self {
        Self(
            OnceLock::new(),
            AtomicBool::new(false),
            RwLock::new(FxHashMap::default()),
            AtomicU64::new(1),
            AtomicUsize::new(0),
            Mutex::new(FxHashMap::default()),
        )
    }
}

impl Handed {
    pub(super) fn get(&self) -> Option<&Arc<dyn Members>> {
        self.0.get()
    }

    #[inline(always)]
    pub(super) fn epoch(&self) -> u64 {
        self.3.load(Ordering::Acquire)
    }

    pub(super) fn object_of(&self, id: WorkerId) -> Option<Arc<dyn Worker>> {
        match self.2.read().get(&id)? {
            Bound::Ambiguous => None,
            Bound::Registry(w) | Bound::Picked(w) => w.upgrade(),
        }
    }

    pub(super) fn set_object(&self, id: WorkerId, worker: Weak<dyn Worker>) {
        self.2.write().insert(id, Bound::Registry(worker));
    }

    pub(super) fn set_ambiguous(&self, id: WorkerId) {
        self.2.write().insert(id, Bound::Ambiguous);
    }

    pub(super) fn remember(&self, id: WorkerId, worker: &Arc<dyn Worker>, epoch: u64) -> u64 {
        let keeps = |bound: &Bound| match bound {
            Bound::Ambiguous => true,
            Bound::Registry(old) => old.strong_count() > 0,
            Bound::Picked(old) => ptr::addr_eq(old.as_ptr(), Arc::as_ptr(worker)),
        };
        if self.2.read().get(&id).is_some_and(keeps) {
            return epoch;
        }
        let mut map = self.2.write();
        if map.get(&id).is_some_and(keeps) {
            return epoch;
        }
        let old = map.insert(id, Bound::Picked(Arc::downgrade(worker)));
        if matches!(old, Some(Bound::Picked(_))) {
            return self.3.fetch_add(1, Ordering::Release) + 1;
        }
        epoch
    }

    pub(super) fn remove_object(&self, id: WorkerId) {
        let mut map = self.2.write();
        map.remove(&id);
        self.3.fetch_add(1, Ordering::Release);
    }

    #[inline(always)]
    pub(super) fn has_leased_workers(&self) -> bool {
        self.4.load(Ordering::Acquire) != 0
    }

    pub(super) fn remember_lease(&self, lease: LeaseId, due: Instant, workers: LeaseWorkers) {
        let mut map = self.5.lock();
        map.insert(
            lease,
            LeaseEntry {
                due,
                dispatched: false,
                workers,
            },
        );
        self.4.store(map.len(), Ordering::Release);
    }

    pub(super) fn mark_lease_dispatched(&self, lease: LeaseId) {
        if !self.has_leased_workers() {
            return;
        }
        if let Some(entry) = self.5.lock().get_mut(&lease) {
            entry.dispatched = true;
        }
    }

    pub(super) fn take_lease_worker(
        &self,
        lease: LeaseId,
        index: u8,
        id: Option<WorkerId>,
    ) -> LeaseWorker {
        if !self.has_leased_workers() {
            return LeaseWorker::Unknown;
        }
        let mut map = self.5.lock();
        let Some(entry) = map.remove(&lease) else {
            return LeaseWorker::Unknown;
        };
        self.4.store(map.len(), Ordering::Release);
        drop(map);
        LeaseWorker::Bound(id.and_then(|id| entry.workers.worker_at(index, id)))
    }

    pub(super) fn release_lease(&self, lease: LeaseId) {
        if !self.has_leased_workers() {
            return;
        }
        let mut map = self.5.lock();
        if map.remove(&lease).is_some() {
            self.4.store(map.len(), Ordering::Release);
        }
    }

    pub(super) fn sweep_leases(&self, now: Instant) {
        if !self.has_leased_workers() {
            return;
        }
        let mut map = self.5.lock();
        map.retain(|_, entry| entry.dispatched || entry.due > now);
        self.4.store(map.len(), Ordering::Release);
    }

    pub(super) fn standing_ids(&self) -> Option<Vec<WorkerId>> {
        let registry = self.get()?;
        let id = |(_, worker): (_, Arc<dyn Worker>)| {
            registry.facts_of(&worker).id_or(worker_id(worker.as_ref()))
        };
        Some(registry.standing().into_iter().map(id).collect())
    }

    /// The `Release` store publishes the spec stored before it: a task that reads the flag set
    /// loads that spec or a later one.
    pub(super) fn owe_read(&self) {
        self.1.store(true, Ordering::Release);
    }

    /// Whether a whole read is owed. The answer clears the flag.
    fn owed(&self) -> bool {
        self.1.swap(false, Ordering::AcqRel)
    }
}

impl fmt::Debug for Handed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handed")
            .field("registry", &self.get().is_some())
            .finish()
    }
}

fn lost_models(held: &[String], worker: &dyn Worker) -> Vec<String> {
    let mut left: FxHashSet<&str> = held.iter().map(String::as_str).collect();
    let mut cards = false;
    worker.any_model(&mut |card| {
        cards = true;
        left.remove(card.id.as_str());
        for alias in &card.aliases {
            left.remove(alias.as_str());
        }
        left.is_empty()
    });
    let kept = |model: &str| !left.contains(model) || (!cards && worker.supports_model(model));
    held.iter().filter(|model| !kept(model)).cloned().collect()
}

/// The pointers are weak: each keeps its address from reuse while the follow holds it.
struct Held {
    id: WorkerId,
    object: Weak<dyn Worker>,
    state: Option<Weak<WorkerRuntime>>,
    models: Option<Vec<String>>,
    first: Option<Box<str>>,
    joined: Option<Joined>,
}

/// Read off the worker's object when taken, so a telling reads through no kept pointer: a host may
/// hand an object it keeps no longer than the call.
#[derive(Debug)]
pub(super) struct Joined {
    pub(super) address: Box<str>,
    pub(super) role: Role,
    pub(super) dp_rank: u16,
    pub(super) ranks: usize,
    pub(super) told: RefCell<Vec<ReportSample>>,
}

impl Joined {
    fn of(worker: &dyn Worker) -> Self {
        let spec = &worker.metadata().spec;
        Self {
            address: worker.url().into(),
            role: stated_role(spec),
            dp_rank: stated_rank(spec),
            ranks: stated_ranks(spec),
            told: RefCell::default(),
        }
    }
}

impl Held {
    fn of(
        id: WorkerId,
        worker: &Arc<dyn Worker>,
        models: Option<Vec<String>>,
        first: Option<Box<str>>,
        keeps_loads: bool,
    ) -> Self {
        let state = worker.runtime_state();
        Self {
            id,
            object: Arc::downgrade(worker),
            state: state.as_ref().map(Arc::downgrade),
            models,
            first,
            joined: keeps_loads.then(|| Joined::of(worker.as_ref())),
        }
    }

    fn holds(&self, worker: &Arc<dyn Worker>) -> bool {
        ptr::addr_eq(self.object.as_ptr(), Arc::as_ptr(worker))
    }

    fn is(&self, worker: &Arc<dyn Worker>) -> bool {
        let inherited = || match (&self.state, worker.runtime_state()) {
            (Some(held), Some(state)) => ptr::eq(held.as_ptr(), Arc::as_ptr(&state)),
            _ => false,
        };
        self.holds(worker) || inherited()
    }
}

type Lost = (WorkerId, Option<ObjectId>, Vec<String>);

pub(super) struct Follow {
    registry: Arc<dyn Members>,
    events: Option<Receiver<WorkerEvent>>,
    workers: FxHashMap<ObjectId, Held>,
    under: FxHashMap<WorkerId, u32>,
    stated: FxHashMap<Box<str>, u32>,
    unread: bool,
    late: bool,
    stating: bool,
    owed: Vec<String>,
    filling: bool,
    listing: Vec<(Box<str>, Weak<dyn Worker>)>,
    lost: Vec<Lost>,
    by_address: FxHashMap<Box<str>, Vec<ObjectId>>,
    indexed: usize,
    pub(super) untold: FxHashSet<ObjectId>,
    pub(super) told_cursor: LoadCursor,
    pub(super) told_gen: u64,
    pub(super) tell_all: bool,
}

impl Follow {
    fn id_of(&mut self, worker: &Arc<dyn Worker>) -> WorkerId {
        let facts = self.registry.facts_of(worker);
        self.stating |= facts.id.is_some();
        facts.id_or(worker_id(worker.as_ref()))
    }

    /// While two workers are held under one id, neither is named: nothing says which of the two the
    /// id is now.
    pub(super) fn joined(&self) -> impl Iterator<Item = (WorkerId, &Joined)> + '_ {
        let alone = |held: &&Held| self.under.get(&held.id) == Some(&1);
        let held = self.workers.values().filter(alone);
        held.filter_map(|held| Some((held.id, held.joined.as_ref()?)))
    }

    pub(super) fn each_object(&self, mut f: impl FnMut(WorkerId, &Arc<dyn Worker>)) {
        for h in self.workers.values() {
            if self.under.get(&h.id) == Some(&1) {
                if let Some(w) = h.object.upgrade() {
                    f(h.id, &w);
                }
            }
        }
    }

    pub(super) fn needs_index(&self) -> bool {
        self.indexed < self.workers.len()
    }

    pub(super) fn joined_object(
        &self,
        object: &ObjectId,
    ) -> Option<(WorkerId, &Joined, &Weak<dyn Worker>)> {
        let h = self.workers.get(object)?;
        (self.under.get(&h.id) == Some(&1))
            .then(|| h.joined.as_ref().map(|j| (h.id, j, &h.object)))
            .flatten()
    }

    pub(super) fn joined_at<'a>(
        &'a self,
        address: &str,
    ) -> impl Iterator<Item = (WorkerId, &'a Joined, &'a Weak<dyn Worker>)> + 'a {
        let objects = self
            .by_address
            .get(address)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        objects
            .iter()
            .filter_map(|object| self.joined_object(object))
    }

    fn unindex_address(&mut self, object: &ObjectId, joined: Option<&Joined>) {
        let Some(joined) = joined else {
            return;
        };
        if let Some(objects) = self.by_address.get_mut(&joined.address) {
            if let Some(pos) = objects.iter().position(|id| id == object) {
                objects.swap_remove(pos);
            }
            if objects.is_empty() {
                self.by_address.remove(&joined.address);
            }
        }
    }

    fn left(&mut self) -> Vec<(WorkerId, Vec<String>)> {
        let mut rows = mem::take(&mut self.lost);
        rows.sort_by_key(|&(id, ..)| id);
        let mut left: Vec<(WorkerId, Vec<String>)> = Vec::new();
        for (id, own, mut lost) in rows {
            let Some(&held) = self.under.get(&id) else {
                continue;
            };
            let mut ask = |worker: &Held| {
                if let Some(named) = &worker.models {
                    lost.retain(|model| !named.contains(model));
                }
            };
            let own = own.and_then(|own| self.workers.get(&own));
            match own.filter(|own| held == 1 && own.id == id) {
                Some(alone) => ask(alone),
                None => {
                    let under = self.workers.values().filter(|worker| worker.id == id);
                    under.for_each(ask);
                }
            }
            match left.last_mut().filter(|(last, _)| *last == id) {
                Some((_, models)) => {
                    lost.retain(|model| !models.contains(model));
                    models.append(&mut lost);
                }
                None => left.push((id, lost)),
            }
        }
        left.retain(|(_, models)| !models.is_empty());
        left
    }

    fn states(&mut self, model: Option<&str>, added: bool) {
        let Some(model) = model else {
            return;
        };
        match self.stated.get_mut(model) {
            Some(count) if added => *count += 1,
            Some(count) if *count > 1 => *count -= 1,
            Some(_) => {
                self.stated.remove(model);
            }
            None if added => {
                self.stated.insert(model.into(), 1);
            }
            None => {}
        }
    }

    fn debug_assert_counts(&self) {
        if !cfg!(debug_assertions) {
            return;
        }
        let mut under = FxHashMap::default();
        let mut stated = FxHashMap::default();
        for held in self.workers.values() {
            *under.entry(held.id).or_insert(0) += 1;
            if let Some(model) = &held.first {
                *stated.entry(model.clone()).or_insert(0) += 1;
            }
        }
        debug_assert_eq!(
            self.under, under,
            "the count under each id is the held workers with that id"
        );
        debug_assert_eq!(
            self.stated, stated,
            "the count of each model is the held workers that stated it"
        );
        let indexed = self.workers.values().filter(|h| h.joined.is_some()).count();
        debug_assert_eq!(
            self.indexed, indexed,
            "the indexed count matches held workers with a Joined entry"
        );
    }

    fn waiting(&self) -> usize {
        self.events.as_ref().map_or(0, Receiver::len)
    }

    fn ready(&mut self) -> Option<Result<WorkerEvent, RecvError>> {
        match self.events.as_mut()?.try_recv() {
            Ok(event) => Some(Ok(event)),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Lagged(lost)) => Some(Err(RecvError::Lagged(lost))),
            Err(TryRecvError::Closed) => Some(Err(RecvError::Closed)),
        }
    }
}

pub(super) async fn next(follow: Option<&mut Follow>) -> Result<WorkerEvent, RecvError> {
    match follow.and_then(|follow| follow.events.as_mut()) {
        Some(events) => events.recv().await,
        None => pending().await,
    }
}

impl InProcess {
    /// A later call is ignored. The task notifies joins and removals itself, so the host calls
    /// neither [`Self::joined`] nor [`Self::forget`].
    pub fn set_registry(&self, registry: Arc<dyn Members>) {
        drop(self.members.0.set(registry));
    }

    /// The subscription is taken before the whole read, so a worker that changes during the read is
    /// heard after it.
    pub(super) fn follow_registry(&self, members: &mut Option<Follow>) -> bool {
        let follow = match members {
            Some(follow) => follow,
            None => {
                let Some(registry) = self.members.get() else {
                    return false;
                };
                members.insert(Follow {
                    registry: Arc::clone(registry),
                    events: None,
                    workers: FxHashMap::default(),
                    under: FxHashMap::default(),
                    stated: FxHashMap::default(),
                    unread: true,
                    late: false,
                    stating: false,
                    owed: Vec::new(),
                    filling: false,
                    listing: Vec::new(),
                    lost: Vec::new(),
                    by_address: FxHashMap::default(),
                    indexed: 0,
                    untold: FxHashSet::default(),
                    told_cursor: LoadCursor::default(),
                    told_gen: 0,
                    tell_all: false,
                })
            }
        };
        follow.unread |= self.members.owed();
        if follow.events.is_none() {
            follow.events = self.held(|| follow.registry.events());
        }
        // Read before the whole read: lists handed during it are found at the next upkeep.
        let handed = self.lists.get().is_some();
        let mut read = false;
        if follow.unread && follow.events.is_some() {
            read = self.held(|| self.read_whole(follow)).is_some();
            follow.unread = !read;
        }
        let again = follow.late;
        follow.late = follow.unread;
        if handed && !follow.filling {
            let owed = read || self.held(|| self.owes_standing(follow)).is_some();
            follow.filling = owed;
        }
        self.fill_owed(follow);
        let mut unstated = self
            .affinity
            .unstated(|model| follow.stated.contains_key(model));
        if !unstated.is_empty() {
            let asked = self.held(|| {
                follow.listing.retain(|(model, worker)| {
                    let named = |(named, _): &(Box<str>, u64)| named == model;
                    let Some(at) = unstated.iter().position(named) else {
                        return true;
                    };
                    let lists =
                        |worker: Arc<dyn Worker>| worker.any_model(&mut |card| *card.id == **model);
                    let listed = worker.upgrade().is_some_and(lists);
                    if listed {
                        unstated.swap_remove(at);
                    }
                    listed
                });
                if unstated.is_empty() {
                    return unstated;
                }
                for (_, worker) in follow.registry.standing() {
                    if unstated.is_empty() {
                        break;
                    }
                    let stated = worker.model_id();
                    unstated.retain(|(model, _)| **model != *stated);
                    worker.any_model(&mut |card| {
                        unstated.retain(|(model, _)| {
                            let listed = **model == *card.id;
                            if listed {
                                let listing = (model.clone(), Arc::downgrade(&worker));
                                follow.listing.push(listing);
                            }
                            !listed
                        });
                        unstated.is_empty()
                    });
                }
                unstated
            });
            if let Some(unstated) = asked {
                self.affinity.let_go(&unstated);
            }
        }
        again
    }

    fn owes_standing(&self, follow: &mut Follow) {
        for (_, worker) in follow.registry.standing() {
            self.owes(follow, &worker);
        }
    }

    /// Hears at most as many events as were there when it began, so a registry that never pauses
    /// holds no caller.
    pub(super) fn follow_so_far(&self, members: &mut Option<Follow>) {
        let ready = members.as_ref().map_or(0, Follow::waiting);
        for _ in 0..ready {
            let Some(event) = members.as_mut().and_then(Follow::ready) else {
                break;
            };
            self.heard(members.as_mut(), event);
        }
    }

    pub(super) fn heard(&self, follow: Option<&mut Follow>, event: Result<WorkerEvent, RecvError>) {
        let Some(follow) = follow else {
            return;
        };
        match self.held(|| self.tells(follow, event)) {
            Some(true) => {}
            Some(false) => {
                follow.events = None;
                follow.unread = true;
            }
            None => follow.unread = true,
        }
        if follow.waiting() == 0 {
            self.fill_owed(follow);
        }
    }

    /// The object is asked after the stages are notified of the event, under its own catch: a panic
    /// of its code costs that worker's fills alone.
    fn owes(&self, follow: &mut Follow, worker: &Arc<dyn Worker>) {
        if self.lists.get().is_none() {
            return;
        }
        if let Some(models) = self.held(|| worker_model_ids(worker)) {
            follow.owed.extend(models);
        }
    }

    fn fill_owed(&self, follow: &mut Follow) {
        if follow.owed.is_empty() {
            return;
        }
        let mut models = mem::take(&mut follow.owed);
        let Some(lists) = self.lists.get() else {
            return;
        };
        models.sort_unstable();
        models.dedup();
        for model in &models {
            let _asked = self.held(|| {
                lists.lists_of(model, &mut |lent| {
                    let _filled = self.held(|| self.members_of(lent));
                });
            });
        }
    }

    fn tells(&self, follow: &mut Follow, event: Result<WorkerEvent, RecvError>) -> bool {
        let membership = matches!(
            event,
            Ok(WorkerEvent::Registered { .. }
                | WorkerEvent::Replaced { .. }
                | WorkerEvent::Removed { .. })
        );
        if membership {
            follow.listing.clear();
        }
        match event {
            Ok(WorkerEvent::Registered { worker_id, worker }) => {
                let id = follow.id_of(&worker);
                self.stands(follow, worker_id, &worker, id, false);
            }
            Ok(WorkerEvent::Replaced {
                worker_id,
                old,
                new,
            }) => {
                // A replacement of another object than the one held is older than a read that found
                // a later one, or follows its worker's removal: it notifies nothing.
                let held = follow.workers.get(&worker_id);
                let takes = held.is_some_and(|held| held.holds(&old));
                if takes {
                    let was = held.map(|held| held.id);
                    let id = follow.id_of(&new);
                    self.stands(follow, worker_id.clone(), &new, id, true);
                    let lost = || lost_models(&worker_model_ids(&old), new.as_ref());
                    if was == Some(id) {
                        let lost = self.held(lost);
                        self.took(follow, id, worker_id, lost);
                    }
                }
                self.owes(follow, &old);
                if !takes {
                    self.owes(follow, &new);
                }
            }
            Ok(WorkerEvent::Removed { worker_id, worker }) => {
                self.gone(follow, &worker_id, Some(&worker));
                self.owes(follow, &worker);
            }
            Ok(WorkerEvent::StatusChanged { .. }) => {}
            Err(RecvError::Lagged(_)) => {
                self.read_whole(follow);
                follow.unread = false;
            }
            Err(RecvError::Closed) => return false,
        }
        self.names_left(follow);
        follow.debug_assert_counts();
        // A host that states ids may have stated one of the event's worker and taken it back before
        // the ask: the read owed here ends with the current ids.
        follow.unread |= membership && follow.stating;
        true
    }

    /// A join that no leave came before has the records forget the id first, so the worker inherits
    /// no sent prefixes of a life the channel dropped.
    fn stands(
        &self,
        follow: &mut Follow,
        object: ObjectId,
        worker: &Arc<dyn Worker>,
        id: WorkerId,
        replaced: bool,
    ) {
        let models = self.held(|| worker_model_ids(worker));
        if self.lists.get().is_some() {
            follow.owed.extend(models.iter().flatten().cloned());
        }
        let doc = self.document.load();
        let tracks_loads = doc.spec.engine().keeps_loads() || doc.counts_ended;
        let first = self.held(|| Box::from(worker.model_id()));
        // Built before the count: a panic of the object's code here
        // leaves the follow's count as it was.
        let record = Held::of(id, worker, models, first, tracks_loads);
        let new_addr = record.joined.as_ref().map(|j| j.address.clone());
        let held = follow.workers.get(&object);
        let counted = held.is_some_and(|was| was.first == record.first);
        if !counted {
            follow.states(record.first.as_deref(), true);
        }
        let previous = follow.workers.insert(object.clone(), record);
        if let Some(was) = &previous {
            if was.joined.is_some() {
                follow.indexed -= 1;
            }
            follow.unindex_address(&object, was.joined.as_ref());
        }
        if let Some(addr) = new_addr {
            follow.indexed += 1;
            follow
                .by_address
                .entry(addr)
                .or_default()
                .push(object.clone());
            if !follow.tell_all {
                follow.untold.insert(object);
            }
        } else {
            follow.untold.remove(&object);
        }
        if let Some(was) = previous {
            if !counted {
                follow.states(was.first.as_deref(), false);
            }
            if was.id == id && (replaced || was.is(worker)) {
                if follow.under.get(&id) == Some(&1) {
                    self.members.set_object(id, Arc::downgrade(worker));
                }
                return;
            }
            self.unnamed(follow, was.id, was.models);
        }
        let held = follow.under.entry(id).or_insert(0);
        *held += 1;
        if *held > 1 {
            self.members.set_ambiguous(id);
            self.left(id);
        } else {
            self.members.set_object(id, Arc::downgrade(worker));
            self.affinity.forget(id);
        }
        self.came(id);
    }

    fn gone(&self, follow: &mut Follow, object: &ObjectId, removed: Option<&Arc<dyn Worker>>) {
        let earlier = |held: &Held| removed.is_some_and(|removed| !held.is(removed));
        if follow.workers.get(object).is_some_and(earlier) {
            return;
        }
        if let Some(was) = follow.workers.remove(object) {
            if was.joined.is_some() {
                follow.indexed -= 1;
            }
            follow.unindex_address(object, was.joined.as_ref());
            follow.untold.remove(object);
            follow.states(was.first.as_deref(), false);
            self.unnamed(follow, was.id, was.models);
        }
    }

    fn unnamed(&self, follow: &mut Follow, was: WorkerId, named: Option<Vec<String>>) {
        match follow.under.get_mut(&was) {
            Some(held) if *held > 1 => {
                *held -= 1;
                if *held == 1 {
                    if let Some(alone) = follow.workers.values().find(|h| h.id == was) {
                        self.members.set_object(was, alone.object.clone());
                    }
                    follow.tell_all = true;
                    follow.untold.clear();
                }
                follow.lost.extend(named.map(|named| (was, None, named)));
            }
            _ => {
                follow.under.remove(&was);
                self.members.remove_object(was);
                self.left(was);
            }
        }
    }

    fn took(&self, follow: &mut Follow, id: WorkerId, own: ObjectId, lost: Option<Vec<String>>) {
        if lost.as_ref().is_none_or(|lost| !lost.is_empty()) {
            self.affinity.forget(id);
        }
        let lost = lost.filter(|lost| !lost.is_empty());
        follow.lost.extend(lost.map(|lost| (id, Some(own), lost)));
    }

    fn names_left(&self, follow: &mut Follow) {
        for (id, models) in follow.left() {
            self.tell(&Membership::Left {
                id,
                models: &models,
            });
        }
    }

    /// Held workers no longer registered go first, then each registered one, then the models ids
    /// left, last the current ids; the host is asked of every worker before the first of these.
    fn read_whole(&self, follow: &mut Follow) {
        follow.listing.clear();
        let standing = follow.registry.standing().into_iter();
        let registered: FxHashMap<ObjectId, (WorkerId, Arc<dyn Worker>)> = standing
            .map(|(object, worker)| (object, (follow.id_of(&worker), worker)))
            .collect();
        follow.tell_all = true;
        follow.untold.clear();
        let held = follow.workers.keys();
        let gone: Vec<ObjectId> = held
            .filter(|object| !registered.contains_key(*object))
            .cloned()
            .collect();
        for object in &gone {
            self.gone(follow, object, None);
        }
        for (object, (id, worker)) in registered {
            let found = |was: &&Held| was.id == id && !was.holds(&worker) && was.is(&worker);
            if let Some(was) = follow.workers.get(&object).filter(found) {
                let asked = || Some(lost_models(was.models.as_ref()?, worker.as_ref()));
                let lost = self.held(asked).flatten();
                self.took(follow, id, object.clone(), lost);
            }
            self.stands(follow, object, &worker, id, false);
        }
        self.names_left(follow);
        follow.debug_assert_counts();
        let standing: Vec<WorkerId> = follow.under.keys().copied().collect();
        self.tell(&Membership::Snapshot(&standing));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/membership/tests/mod.rs"]
pub(super) mod tests;
