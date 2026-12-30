use std::{
    cell::RefCell,
    fmt,
    future::pending,
    mem, ptr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, Weak,
    },
};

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
        records::worker_id,
        view::{FixedFacts, WorkerId},
    },
    load::load_report::ReportSample,
    stages::Lifecycle,
    tracking::lease::Membership,
};

/// The engine's task calls every method, so a blocking call delays upkeep and load snapshots.
/// [`InProcess::apply`] calls [`Self::standing`] and [`Self::facts_of`] under `telling`: neither
/// may call [`InProcess::forget`], [`InProcess::joined`] or [`InProcess::apply`]. A wrapping host
/// must hand on [`Worker::runtime_state`] and override [`Self::load_source`] for its monitor.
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

    /// `Some`: the id [`Self::standing`] and the events give the worker at `url`, if one stands.
    /// `None`: no URL index here, so each load snapshot scans every followed worker instead.
    fn id_by_url(&self, _url: &str) -> Option<Option<ObjectId>> {
        None
    }

    /// `Some`: the standing worker under `id` from [`Self::standing`] or events, if one stands.
    /// `None`: no id index here, so an expired handle falls back to a [`Self::standing`] scan.
    fn worker(&self, _id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
        None
    }

    /// `Some`: the monitor's publishing handle for a wrapped `w` under `id` (asked for
    /// [`Self::events`] objects too). `None`: `w` itself is the handle the load monitor samples.
    fn load_source(&self, _id: &ObjectId, _w: &Arc<dyn Worker>) -> Option<Option<Arc<dyn Worker>>> {
        None
    }
}

impl<G: Generation> Members for WorkerRegistry<G> {
    fn events(&self) -> Receiver<WorkerEvent> {
        self.subscribe_events()
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        self.get_all_with_ids()
    }

    fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
        Some(self.get_id_by_url(url))
    }

    fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
        Some(self.get(id))
    }
}

#[derive(Default)]
pub(super) struct Handed(OnceLock<Arc<dyn Members>>, AtomicBool);

impl Handed {
    pub(super) fn get(&self) -> Option<&Arc<dyn Members>> {
        self.0.get()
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

pub(super) type Samples = RefCell<Vec<ReportSample>>;
type WorkerPair = (Arc<dyn Worker>, Arc<dyn Worker>);
pub(super) type Joined<'a> = (Arc<dyn Worker>, Arc<dyn Worker>, Option<&'a Samples>);

/// The pointers are weak: each keeps its address from reuse while the follow holds it.
struct Held {
    id: WorkerId,
    object: Weak<dyn Worker>,
    source: Option<Weak<dyn Worker>>,
    state: Option<Weak<WorkerRuntime>>,
    models: Option<Vec<String>>,
    told: Option<RefCell<Vec<ReportSample>>>,
}

impl Held {
    fn of(
        id: WorkerId,
        worker: &Arc<dyn Worker>,
        source: Option<&Arc<dyn Worker>>,
        models: Option<Vec<String>>,
        keeps_loads: bool,
    ) -> Self {
        let state = worker.runtime_state();
        Self {
            id,
            object: Arc::downgrade(worker),
            source: source.map(Arc::downgrade),
            state: state.as_ref().map(Arc::downgrade),
            models,
            told: keeps_loads.then(RefCell::default),
        }
    }

    fn holds_source(&self, w: &Arc<dyn Worker>) -> bool {
        matches!(&self.source, Some(s) if ptr::addr_eq(s.as_ptr(), Arc::as_ptr(w)))
    }

    fn holds(&self, worker: &Arc<dyn Worker>) -> bool {
        ptr::addr_eq(self.object.as_ptr(), Arc::as_ptr(worker)) || self.holds_source(worker)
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
    unread: bool,
    late: bool,
    stating: bool,
    owed: Vec<String>,
    filling: bool,
    listing: Vec<(Box<str>, Weak<dyn Worker>)>,
    lost: Vec<Lost>,
    pub(super) untold: FxHashSet<ObjectId>,
    pub(super) told_cursor: LoadCursor,
    pub(super) told_gen: Option<u64>,
    pub(super) tell_all: bool,
}

pub(super) type StandingCache = Option<Result<FxHashMap<ObjectId, Arc<dyn Worker>>, ()>>;

impl Follow {
    fn id_of(&mut self, worker: &Arc<dyn Worker>) -> WorkerId {
        let facts = self.registry.facts_of(worker);
        self.stating |= facts.id.is_some();
        facts.id_or(worker_id(worker.as_ref()))
    }

    fn source_of(&self, id: &ObjectId, w: &Arc<dyn Worker>) -> Option<Arc<dyn Worker>> {
        let src = self.registry.load_source(id, w);
        src.unwrap_or_else(|| Some(Arc::clone(w)))
    }

    fn alone(&self, held: &Held) -> bool {
        self.under.get(&held.id) == Some(&1)
    }

    /// While two workers are held under one id, neither is named: nothing says which of the two the
    /// id is now.
    #[cfg(test)]
    pub(super) fn joined(&self) -> impl Iterator<Item = WorkerId> + '_ {
        let one = |h: &Held| {
            (h.object.strong_count() > 0 && self.alone(h) && h.told.is_some()).then_some(h.id)
        };
        self.workers.values().filter_map(one)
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

    fn debug_assert_counts(&self) {
        if !cfg!(debug_assertions) {
            return;
        }
        let mut under = FxHashMap::default();
        for held in self.workers.values() {
            *under.entry(held.id).or_insert(0) += 1;
        }
        debug_assert_eq!(
            self.under, under,
            "the count under each id is the held workers with that id"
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
    pub(super) fn delta_objects<'a>(
        &self,
        follow: &mut Follow,
        mut changed: impl Iterator<Item = &'a str>,
    ) -> Option<Vec<ObjectId>> {
        changed.try_fold(Vec::new(), |mut urls, url| {
            let found = self.held(|| follow.registry.id_by_url(url));
            if found.is_none() {
                (follow.unread, follow.late) = (true, true);
            }
            urls.extend(found??.filter(|obj| !follow.untold.contains(obj)));
            Some(urls)
        })
    }

    pub(super) fn joined_object<'a>(
        &self,
        follow: &'a mut Follow,
        object: &ObjectId,
        standing: &mut StandingCache,
        require_told: bool,
    ) -> Option<(WorkerId, Joined<'a>)> {
        let mut run = || -> Result<Option<WorkerPair>, ()> {
            let Some(held) = follow
                .workers
                .get(object)
                .filter(|h| !require_told || h.told.is_some())
            else {
                return Ok(None);
            };
            let mut worker = match held.object.upgrade() {
                Some(_) if !follow.alone(held) => return Ok(None),
                upgraded => upgraded,
            };
            let mut reacquired = false;
            let (w, source) = loop {
                let w = match worker.take() {
                    Some(w) => Some(w),
                    None => {
                        reacquired = true;
                        match self.held(|| follow.registry.worker(object)).ok_or(())? {
                            Some(w) => w,
                            None => {
                                let f = || follow.registry.standing().into_iter().collect();
                                let all = standing.get_or_insert_with(|| self.held(f).ok_or(()));
                                all.as_ref().ok().ok_or(())?.get(object).cloned()
                            }
                        }
                    }
                };
                let Some(w) = w else { return Ok(None) };
                let Some(src) = self.held(|| follow.source_of(object, &w)).ok_or(())? else {
                    return Ok(None);
                };
                if reacquired || follow.workers[object].holds_source(&src) {
                    break (w, src);
                }
            };
            if reacquired {
                let id = self.held(|| follow.id_of(&w)).ok_or(())?;
                let h = &follow.workers[object];
                if id != h.id || !h.holds_source(&source) {
                    let lost_from = (h.id == id).then(|| h.models.clone()).flatten();
                    let stand = || self.stands(follow, object.clone(), &w, Some(&source), id, true);
                    self.held(stand).ok_or(())?;
                    if let Some(models) = lost_from {
                        let lost = self.held(|| lost_models(&models, w.as_ref()));
                        self.took(follow, id, object.clone(), lost);
                    }
                    self.names_left(follow);
                    follow.debug_assert_counts();
                    follow.unread |= follow.stating;
                    follow.untold.remove(object);
                }
            }
            Ok(Some((w, source)))
        };
        let (worker, source) = run().unwrap_or_else(|()| {
            (follow.unread, follow.late) = (true, true);
            follow.untold.insert(object.clone());
            None
        })?;
        let held = &follow.workers[object];
        let told = held.told.as_ref();
        (follow.alone(held) && (!require_told || told.is_some()))
            .then_some((held.id, (worker, source, told)))
    }

    pub(super) fn for_each_joined(
        &self,
        follow: &mut Follow,
        standing: &mut StandingCache,
        require_told: bool,
        mut tell: impl FnMut(WorkerId, Joined<'_>),
    ) {
        for pass in 0..2 {
            for object in follow.workers.keys().cloned().collect::<Vec<_>>() {
                if pass == 0 || !follow.untold.contains(&object) {
                    if let Some((id, w)) =
                        self.joined_object(follow, &object, standing, require_told)
                    {
                        tell(id, w);
                    }
                }
            }
            if !mem::take(&mut follow.tell_all) {
                break;
            }
        }
    }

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
                    unread: true,
                    late: false,
                    stating: false,
                    owed: Vec::new(),
                    filling: false,
                    listing: Vec::new(),
                    lost: Vec::new(),
                    untold: FxHashSet::default(),
                    told_cursor: LoadCursor::default(),
                    told_gen: None,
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
        let again = follow.late && !follow.unread;
        follow.late = follow.unread;
        if handed && !follow.filling {
            let owed = read || self.held(|| self.owes_standing(follow)).is_some();
            follow.filling = owed;
        }
        self.fill_owed(follow);
        let mut unstated = self.affinity.unstated();
        if !unstated.is_empty() {
            let asked = self.held(|| {
                follow.listing.retain(|(model, worker)| {
                    if !unstated.contains_key(model) {
                        return true;
                    }
                    let lists = |worker: Arc<dyn Worker>| {
                        worker.model_id() == &**model
                            || worker.any_model(&mut |card| *card.id == **model)
                    };
                    let listed = worker.upgrade().is_some_and(lists);
                    if listed {
                        unstated.remove(model);
                    }
                    listed
                });
                if unstated.is_empty() {
                    return unstated;
                }
                for (_, worker) in follow.registry.standing() {
                    let mut take = |name: &str| {
                        if let Some((model, _)) = unstated.remove_entry(name) {
                            follow.listing.push((model, Arc::downgrade(&worker)));
                        }
                        unstated.is_empty()
                    };
                    if take(worker.model_id()) || worker.any_model(&mut |card| take(&card.id)) {
                        break;
                    }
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
            None => (follow.unread, follow.late) = (true, true),
        }
        // A change of a worker's state owes nothing.
        if follow.waiting() == 0 && !follow.owed.is_empty() {
            self.fill_owed(follow);
            self.recheck();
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
                    let _filled = self.held(|| {
                        let members = self.members_of(lent);
                        if self.document.load().spec.has_pd_overflow() {
                            if let Some(records) = members.records.get() {
                                if let Some(index) = records.overflow_index() {
                                    self.register_overflow_pool(index);
                                    if let Some(newest) = self.loads.kept() {
                                        index.sync_loads(&newest);
                                    } else {
                                        index.drain_deferred_refreshes();
                                    }
                                }
                            }
                        }
                    });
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
                let src = follow.source_of(&worker_id, &worker);
                self.stands(follow, worker_id, &worker, src.as_ref(), id, false);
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
                    let src = follow.source_of(&worker_id, &new);
                    self.stands(follow, worker_id.clone(), &new, src.as_ref(), id, true);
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
        source: Option<&Arc<dyn Worker>>,
        id: WorkerId,
        replaced: bool,
    ) {
        let models = self.held(|| worker_model_ids(worker));
        if self.lists.get().is_some() {
            follow.owed.extend(models.iter().flatten().cloned());
        }
        let document = self.document.load();
        let keeps_loads = document.spec.engine().keeps_loads();
        // Built before the count: a panic of the object's code here
        // leaves the follow's count as it was.
        let record = Held::of(id, worker, source, models, keeps_loads);
        let previous = follow.workers.insert(object.clone(), record);
        if keeps_loads || document.counts_ended {
            if !follow.tell_all {
                follow.untold.insert(object);
            }
        } else {
            follow.untold.remove(&object);
        }
        if let Some(was) = previous {
            if was.id == id && (replaced || was.is(worker)) {
                return;
            }
            self.unnamed(follow, was.id, was.models);
        }
        let held = follow.under.entry(id).or_insert(0);
        *held += 1;
        if *held > 1 {
            self.left(id);
        } else {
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
            follow.untold.remove(object);
            self.unnamed(follow, was.id, was.models);
        }
    }

    fn unnamed(&self, follow: &mut Follow, was: WorkerId, named: Option<Vec<String>>) {
        match follow.under.get_mut(&was) {
            Some(held) if *held > 1 => {
                *held -= 1;
                if *held == 1 {
                    follow.tell_all = true;
                    follow.untold.clear();
                }
                follow.lost.extend(named.map(|named| (was, None, named)));
            }
            _ => {
                follow.under.remove(&was);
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
        let registered: FxHashMap<ObjectId, _> = standing
            .map(|(object, worker)| {
                let (id, src) = (follow.id_of(&worker), follow.source_of(&object, &worker));
                (object, (id, worker, src))
            })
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
        for (object, (id, worker, src)) in registered {
            let found = |was: &&Held| was.id == id && !was.holds(&worker) && was.is(&worker);
            if let Some(was) = follow.workers.get(&object).filter(found) {
                let asked = || Some(lost_models(was.models.as_ref()?, worker.as_ref()));
                let lost = self.held(asked).flatten();
                self.took(follow, id, object.clone(), lost);
            }
            self.stands(follow, object, &worker, src.as_ref(), id, false);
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
