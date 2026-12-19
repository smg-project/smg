//! The engine follows its host's worker registry.
//!
//! A host hands the engine its registry once
//! ([`InProcess::set_registry`], whose doc is the rule a host reads).
//! The engine's own task ([`InProcess::run`]) then reads the registry's
//! events and notifies the spec's stages of a worker that joined or was
//! removed, as [`InProcess::joined`] and [`InProcess::forget`] do.
//!
//! The stages are notified of a worker under the id its host states of
//! it ([`Members::facts_of`], [`FixedFacts::id_or`]). The follow keeps the id
//! it notified each worker's join under, by the registry's own id of the
//! worker ([`Follow`]): a leave names the id notified at the join, and the
//! host is not asked of a worker that is gone. Beside the id it keeps weak
//! pointers to the worker's object and to its state: each event carries
//! the object it speaks of, and the follow reads by them which life of the
//! registry's id the event is of. A replacement inherits its worker's
//! state, and a registration builds its own.
//!
//! A new spec's stages are notified of the registered workers by the call
//! that puts it in force, on its caller's thread ([`InProcess::apply`]):
//! each as joined, then the current ids. The follow owes a whole read
//! after it, at the task's next upkeep. That read notifies nothing of a
//! worker it holds unchanged, and rewrites what a telling of load reports
//! reads of each, by the new spec's stages.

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
        records::{stated_rank, stated_ranks, stated_role, worker_id},
        view::{FixedFacts, Role, WorkerId},
    },
    load::load_report::ReportSample,
    stages::Lifecycle,
    tracking::lease::Membership,
};

/// A host's worker registry, as far as the engine follows it: its events, the workers in it,
/// and what the host says of a worker beside its object. The worker crate's registry is one,
/// of a host that states no id of its own.
///
/// # Invariants
///
/// - The engine's task calls all three: a call that blocks holds back the upkeep and the
///   newest load snapshot.
/// - [`InProcess::apply`] and [`InProcess::apply_before_publish`] call the last two on their
///   caller's thread, under the `telling` lock: neither may call [`InProcess::forget`],
///   [`InProcess::joined`], [`InProcess::apply`] or [`InProcess::apply_before_publish`], and a
///   lock either takes may not be held across a call into the engine.
/// - A life is an object or its state ([`Worker::runtime_state`]): a wrapping host must hand
///   that state on, else a removal notifies no leave and a whole read a leave and join of each.
/// - A replacement notifies only where its `old` is the object the follow holds. A host that
///   wraps each event anew so has none notify, and a changed id waits for the next whole read.
/// - A registry registers a new object at each registration: one it removed and registers again
///   is read as the life that was removed.
pub trait Members: Send + Sync {
    /// A subscription to the registry's events from this call on.
    fn events(&self) -> Receiver<WorkerEvent>;

    /// Every worker in the registry, whatever its status, with the
    /// registry's own id of it.
    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)>;

    /// What the host states of `worker` with each list that holds it
    /// ([`LentList::facts`](crate::engine::LentList::facts)): its id ([`FixedFacts::id_or`]), by
    /// default the fingerprint of its address. An id the lists name that this states of no
    /// registered worker is in no whole read's snapshot: the stages drop what they keep under it.
    ///
    /// # Invariants
    ///
    /// - Asked on the engine's task after the registry's write, the object maybe replaced since.
    ///   A host that keeps the id with the object answers of it: each replacement under its id.
    /// - A host that keeps the id by address answers of the worker now there: an id current only
    ///   between two replacements heard together is notified to no stage.
    /// - An id stated and taken back before the event of its worker's registration or removal is
    ///   notified to no stage.
    /// - From the first ask answered with an id, each membership event owes a whole read at the
    ///   next upkeep: its snapshot drops what requests left under an id taken back.
    /// - Before that first answer, what requests left under an id taken back waits for the next
    ///   whole read.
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

/// The registry a host handed the engine ([`InProcess::set_registry`]),
/// and whether the engine's task owes a whole read of it: a new spec was
/// put in force since its last one ([`InProcess::apply`]).
#[derive(Default)]
pub(super) struct Handed(OnceLock<Arc<dyn Members>>, AtomicBool);

impl Handed {
    /// The registry the host handed: none until it hands one.
    pub(super) fn get(&self) -> Option<&Arc<dyn Members>> {
        self.0.get()
    }

    /// The ids of the workers in the handed registry, each as its host
    /// states it: what a new spec's stages are notified of before its
    /// first decision. None where no registry was handed.
    pub(super) fn standing_ids(&self) -> Option<Vec<WorkerId>> {
        let registry = self.get()?;
        let id = |(_, worker): (_, Arc<dyn Worker>)| {
            registry.facts_of(&worker).id_or(worker_id(worker.as_ref()))
        };
        Some(registry.standing().into_iter().map(id).collect())
    }

    /// A new spec is in force: the task reads the registry whole at its
    /// next step. The `Release` store publishes the spec stored before it:
    /// a task that reads the flag set loads that spec or a later one.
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

/// The model ids of `held` that `worker` no longer answers to, in the order of `held`: those no
/// card answers to by its id or an alias. A worker that lists no card is asked for each id
/// ([`Worker::supports_model`]): one that answers to every name keeps them all, and one built
/// with an empty list keeps none.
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

/// What the follow notified of one worker: the id it notified the worker's
/// join under, the worker's object, and the state the object keeps
/// ([`Worker::runtime_state`]). The pointers are weak: each names what it
/// points at, and keeps its address from reuse while the follow holds it.
struct Held {
    id: WorkerId,
    object: Weak<dyn Worker>,
    state: Option<Weak<WorkerRuntime>>,
    /// The model ids the object named when taken, none if its code panicked at the ask: what a
    /// whole read judges another object of this life by ([`lost_models`]).
    models: Option<Vec<String>>,
    /// The model the object stated as its own when taken ([`Worker::model_id`]), counted in
    /// [`Follow::stated`]; none if its code panicked at the ask.
    first: Option<Box<str>>,
    /// What a telling of load reports reads of the worker: none where the
    /// spec has no stage that keeps them, and then nothing is read for it.
    joined: Option<Joined>,
}

/// What a telling of load reports reads of a joined worker
/// ([`Follow::joined`]): its address, and its role, its rank and how many
/// ranks it stands for, as a list's record states them. Read off the
/// worker's object where the follow takes it: at the event of its join,
/// and again at a replacement and at a whole read. So a telling reads
/// through no pointer the follow keeps: a host may hand the follow an
/// object it keeps no longer than the call.
#[derive(Debug)]
pub(super) struct Joined {
    pub(super) address: Box<str>,
    pub(super) role: Role,
    pub(super) dp_rank: u16,
    /// How many ranks the worker object stands for ([`stated_ranks`]): a report of several
    /// rows is told its named values where it lists that many.
    pub(super) ranks: usize,
    /// The samples of the last report the stages were told for this
    /// record ([`report_samples`](crate::load::load_report::report_samples)):
    /// none until its first.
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

    /// Whether `worker` is the object held.
    fn holds(&self, worker: &Arc<dyn Worker>) -> bool {
        ptr::addr_eq(self.object.as_ptr(), Arc::as_ptr(worker))
    }

    /// Whether `worker` is of the life held: the object held, or one that
    /// keeps its state. A replacement inherits its worker's state, and a
    /// registration builds its own.
    fn is(&self, worker: &Arc<dyn Worker>) -> bool {
        let inherited = || match (&self.state, worker.runtime_state()) {
            (Some(held), Some(state)) => ptr::eq(held.as_ptr(), Arc::as_ptr(&state)),
            _ => false,
        };
        self.holds(worker) || inherited()
    }
}

/// The models one worker named under an id and no longer names
/// ([`Follow::lost`]): the id, the models, and the registry's id of the
/// worker where a replacement took them. That worker's record is the one
/// asked where the id holds no other ([`Follow::left`]).
type Lost = (WorkerId, Option<ObjectId>, Vec<String>);

/// The engine's follow of its host's registry: the registry, the
/// subscription, and what it notified of each worker, by the registry's
/// own id of the worker. It keeps only weak pointers to a worker: the
/// registry holds the workers.
pub(super) struct Follow {
    registry: Arc<dyn Members>,
    /// The subscription. None at the follow's start and after a channel
    /// closed, until the task's next upkeep takes one.
    events: Option<Receiver<WorkerEvent>>,
    workers: FxHashMap<ObjectId, Held>,
    /// How many workers the follow holds under each id it notified: the
    /// current ids.
    under: FxHashMap<WorkerId, u32>,
    /// How many held workers stated each model as their own ([`Held::first`]). A record of sent
    /// prefixes under a model not here may be one no list reads: the upkeep asks the registry.
    stated: FxHashMap<Box<str>, u32>,
    /// A whole read is owed at the next upkeep: at the start, after a channel closed, after an
    /// event lost to a host panic, and after a membership event of a host that states ids.
    unread: bool,
    /// The last upkeep owed a whole read and did not make it: the host's code panicked in the
    /// subscription or the read. The next upkeep says so ([`InProcess::follow_registry`]).
    late: bool,
    /// The host stated an id of a worker at some ask: it can state an id and take it back
    /// between the registry's write and the follow's ask.
    stating: bool,
    /// The models whose lists are owed a fill before their requests ([`InProcess::set_lists`]):
    /// those served by the workers of events heard since the last fill; empty with no lists handed.
    owed: Vec<String>,
    /// Every current list was owed a fill since the program handed its lists (maybe after the
    /// task's first poll): by a whole read, or by the upkeep that found them handed.
    filling: bool,
    /// The workers the upkeep's last ask found listing a record's model by a card, with that
    /// model. Emptied at each membership event and whole read, as the worker may have left.
    listing: Vec<(Box<str>, Weak<dyn Worker>)>,
    /// The models workers lost under their ids, until [`Self::left`] answers them. Kept here so
    /// what a read found before a host panic is answered after the next event or read.
    lost: Vec<Lost>,
    /// Joined workers indexed by address for O(changed) load tellings.
    by_address: FxHashMap<Box<str>, Vec<ObjectId>>,
    /// Live joined workers added or replaced since the last load telling.
    pub(super) untold: FxHashSet<ObjectId>,
    /// Cursor of the last load snapshot delivered by `tell_loads`.
    pub(super) told_cursor: LoadCursor,
    /// Set when membership changes require the next `tell_loads` to visit every joined worker.
    pub(super) tell_all: bool,
}

impl Follow {
    /// The id the stages are notified of `worker` under: the one its host
    /// states, or the fingerprint of its address. A host that states one is
    /// known from here on as one that states ids.
    fn id_of(&mut self, worker: &Arc<dyn Worker>) -> WorkerId {
        let facts = self.registry.facts_of(worker);
        self.stating |= facts.id.is_some();
        facts.id_or(worker_id(worker.as_ref()))
    }

    /// The workers the task notified the stages of as joined, each with the
    /// id of its join and what a telling of load reports reads of it: those
    /// the follow holds alone under their id. While it holds two workers
    /// under one id (the id's next life before the earlier one's removal)
    /// it names neither: nothing says which of the two the id is now.
    pub(super) fn joined(&self) -> impl Iterator<Item = (WorkerId, &Joined)> + '_ {
        let alone = |held: &&Held| self.under.get(&held.id) == Some(&1);
        let held = self.workers.values().filter(alone);
        held.filter_map(|held| Some((held.id, held.joined.as_ref()?)))
    }

    pub(super) fn joined_object(&self, object: &ObjectId) -> Option<(WorkerId, &Joined)> {
        let held = self.workers.get(object)?;
        (self.under.get(&held.id) == Some(&1))
            .then(|| held.joined.as_ref().map(|joined| (held.id, joined)))
            .flatten()
    }

    pub(super) fn joined_at<'a>(
        &'a self,
        address: &str,
    ) -> impl Iterator<Item = (WorkerId, &'a Joined)> + 'a {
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

    /// Empties [`Self::lost`] into the models each id left, one answer per id in the ids'
    /// order: the lost models no worker held under the id names, as the records are at the
    /// call. Its caller asks once the leaves and joins of an event or a whole read are notified.
    /// An id the follow holds no worker under gets no answer: its leave notified every model.
    ///
    /// # Invariants
    ///
    /// - A worker names what it named when taken ([`Held::models`]): its cards' ids, or its own
    ///   model where it lists none. An alias alone names nothing; no models kept names none.
    /// - The worker that lost the models is asked by its current record: a loss kept from an
    ///   unfinished read is not notified once a later object of it names the model again.
    /// - A worker of every role is asked.
    fn left(&mut self) -> Vec<(WorkerId, Vec<String>)> {
        let mut rows = mem::take(&mut self.lost);
        // Groups the losses of an id's workers, in the order kept.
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

    /// One more held worker states `model` as its own (`added`), or one
    /// fewer. Nothing for a worker whose code panicked at the ask.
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

    /// In a debug build, stops where [`Self::under`] or [`Self::stated`] is not the count of
    /// the held workers by id or by the model each stated when taken ([`Held::first`]).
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
    }

    /// How many events wait on the subscription, the dropped ones counted.
    fn waiting(&self) -> usize {
        self.events.as_ref().map_or(0, Receiver::len)
    }

    /// The registry's next event, where one is ready on the subscription.
    fn ready(&mut self) -> Option<Result<WorkerEvent, RecvError>> {
        match self.events.as_mut()?.try_recv() {
            Ok(event) => Some(Ok(event)),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Lagged(lost)) => Some(Err(RecvError::Lagged(lost))),
            Err(TryRecvError::Closed) => Some(Err(RecvError::Closed)),
        }
    }
}

/// The registry's next event on the follow's subscription. Never ready
/// while the engine follows none, or its follow holds no subscription.
pub(super) async fn next(follow: Option<&mut Follow>) -> Result<WorkerEvent, RecvError> {
    match follow.and_then(|follow| follow.events.as_mut()) {
        Some(events) => events.recv().await,
        None => pending().await,
    }
}

impl InProcess {
    /// Hands the engine its host's worker registry, once, at the host's start; a later call is
    /// ignored. The engine keeps it for its own life and reads it only off a request's path.
    ///
    /// The engine's task ([`Self::run`]) notifies the spec's stages of each join and removal,
    /// so the host calls neither [`Self::joined`] nor [`Self::forget`]; the session table is
    /// notified of nothing. A worker is notified under the id its host states of it
    /// ([`Members::facts_of`]), the id a list's records name it by. `Registered` notifies a
    /// join; `Removed` a leave of the id notified at the join; `StatusChanged` nothing. Of an
    /// object the follow holds, `Replaced` notifies nothing where the id is unchanged and the
    /// new object serves every model of the old, the models the id left where it no longer
    /// serves one ([`Membership::Left`]), and a leave and a join where the id changed.
    ///
    /// # Invariants
    ///
    /// - An id names one worker: another registered under a held id or a held worker's registry
    ///   id is a next life, a leave and a join; the earlier one's removal then notifies no leave.
    /// - While two workers are held under one id, the id left only models neither named when taken
    ///   ([`worker_model_ids`]), and a leave of either is notified as those models instead.
    /// - A subscription that falls behind loses the oldest events: the task reads the registry
    ///   whole, notifies what changed, and last the current ids ([`Membership::Snapshot`]).
    /// - Of a host that states ids, each registration, replacement and removal also owes a whole
    ///   read at the next upkeep, which drops what requests left under an id taken back.
    /// - After a channel closed, the task takes another subscription and reads whole, once a
    ///   second for as long as the host hands a closed one.
    pub fn set_registry(&self, registry: Arc<dyn Members>) {
        // The first registry handed is kept.
        drop(self.members.0.set(registry));
    }

    /// The follow's part of the task's upkeep. It starts the follow of the handed registry,
    /// takes a subscription where it holds none, then makes an owed whole read: the subscription
    /// comes first, so a worker that changes during the read is heard after it. A panic of the
    /// host's code in either step is held and counted ([`Self::upkeep_faults`]), and the step is
    /// owed again at the next upkeep. Then it pays the owed fills ([`Self::fill_owed`]), even
    /// with events still waiting. Last, a record of sent prefixes that no table holds, under a
    /// model no held worker stated ([`super::overlap::Affinity::unstated`]), is dropped with its
    /// places where no registered worker states its model or lists it by a card's id and no
    /// table took it during the ask ([`super::overlap::Affinity::let_go`]). A panic of the
    /// host's code in that ask is held and counted, and every record stays. It answers whether
    /// the upkeep before this one owed a whole read and did not make it.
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
                    untold: FxHashSet::default(),
                    told_cursor: LoadCursor::default(),
                    tell_all: false,
                })
            }
        };
        follow.unread |= self.members.owed();
        if follow.events.is_none() {
            follow.events = self.held(|| follow.registry.events());
        }
        // Read before the whole read: lists handed during it are found at
        // the next upkeep.
        let handed = self.lists.get().is_some();
        let mut read = false;
        if follow.unread && follow.events.is_some() {
            read = self.held(|| self.read_whole(follow)).is_some();
            follow.unread = !read;
        }
        // The load reports wait for this answer. A failed read writes no record of a worker it
        // read (each is asked first), so the telling after it covers only workers an event wrote
        // since the snapshot at hand: one that joined, or a held one written again.
        let again = follow.late;
        follow.late = follow.unread;
        // The program handed its lists since the follow last owed every
        // current list: a whole read owed them, or else they are owed here,
        // once.
        if handed && !follow.filling {
            let owed = read || self.held(|| self.owes_standing(follow)).is_some();
            follow.filling = owed;
        }
        // What the whole read owes, and what events heard while another
        // still waited on the subscription left owed.
        self.fill_owed(follow);
        let mut unstated = self
            .affinity
            .unstated(|model| follow.stated.contains_key(model));
        if !unstated.is_empty() {
            // A worker the last ask found listing a record's model is asked first, alone: the
            // record stays while it lists it. Then each registered worker is asked once, for its
            // own model and each card's id, until every record named has a worker that lists it.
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

    /// Every current list is owed a fill: the lists of each model a
    /// registered worker serves. The follow's upkeep asks for it once,
    /// where it finds the program's lists handed after its whole read.
    fn owes_standing(&self, follow: &mut Follow) {
        for (_, worker) in follow.registry.standing() {
            self.owes(follow, &worker);
        }
    }

    /// Hears the events ready on the follow's subscription, each as the
    /// task hears it ([`Self::heard`]), before the task's next step: at
    /// most as many as were there when it began, so a registry that never
    /// pauses holds no caller. A telling of load reports asks for it first,
    /// so the stages hear a report of a worker after its join. It runs no
    /// step of the follow's upkeep ([`Self::follow_registry`]): a
    /// subscription the follow lacks, and a whole read it owes after a
    /// closed channel or a panic, wait for the next upkeep, however many
    /// snapshots come first. An event that says the channel dropped events
    /// reads the registry whole here, as at the task's own step.
    pub(super) fn follow_so_far(&self, members: &mut Option<Follow>) {
        let ready = members.as_ref().map_or(0, Follow::waiting);
        for _ in 0..ready {
            let Some(event) = members.as_mut().and_then(Follow::ready) else {
                break;
            };
            self.heard(members.as_mut(), event);
        }
    }

    /// One event of the registry's channel, heard by the engine's task. A
    /// closed channel takes nothing the follow holds: the follow lets the
    /// subscription go, and owes another and a whole read at the task's
    /// next upkeep. A panic of the host's own code at the event is held and
    /// counted ([`Self::upkeep_faults`]): the event is lost, so the follow
    /// owes a whole read then too. After the event the fills the follow
    /// owes are paid, once no further event is ready ([`Self::fill_owed`]).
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
        // The lists the event's worker is in were published again. They
        // are filled once no further event is ready: of events heard
        // together, each model's lists are asked once.
        if follow.waiting() == 0 {
            self.fill_owed(follow);
        }
    }

    /// Under an engine handed its lists ([`Self::set_lists`]), owes a fill to the lists of the
    /// models `worker` names now. The object is asked after the stages are notified of the
    /// event, under its own catch: a panic of its code is held and counted
    /// ([`Self::upkeep_faults`]) and costs that worker's fills alone. [`Self::stands`] owes the
    /// lists of an object the follow takes.
    fn owes(&self, follow: &mut Follow, worker: &Arc<dyn Worker>) {
        if self.lists.get().is_none() {
            return;
        }
        if let Some(models) = self.held(|| worker_model_ids(worker)) {
            follow.owed.extend(models);
        }
    }

    /// Asks the program once for each owed model's lists
    /// ([`ModelLists::lists_of`](crate::engine::in_process::lists::ModelLists::lists_of)) and
    /// each list for its value ([`Self::members_of`]), which fills a cell that holds none. A
    /// list refused for its facts is held and counted ([`Self::upkeep_faults`]) and costs its
    /// own fill alone; a panic of the program's code costs only that model's unhanded lists.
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

    /// Notifies the spec's stages of one event of the registry's channel,
    /// by the rule of this file. Whether the channel is still open.
    fn tells(&self, follow: &mut Follow, event: Result<WorkerEvent, RecvError>) -> bool {
        let membership = matches!(
            event,
            Ok(WorkerEvent::Registered { .. }
                | WorkerEvent::Replaced { .. }
                | WorkerEvent::Removed { .. })
        );
        // A membership event may take the worker the last ask found
        // listing a model out of the registry: the next upkeep asks anew.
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
                // A replacement of another object than the one held is
                // older than a read that found a later one, or its worker's
                // removal was heard first: it notifies nothing.
                let held = follow.workers.get(&worker_id);
                let takes = held.is_some_and(|held| held.holds(&old));
                if takes {
                    let was = held.map(|held| held.id);
                    let id = follow.id_of(&new);
                    self.stands(follow, worker_id.clone(), &new, id, true);
                    // Kept under its id: the models the new object no longer serves go to
                    // `Self::took`, and a panic of the objects' code is a lost model no
                    // notification can name. A changed id was notified by `Self::stands`.
                    let lost = || lost_models(&worker_model_ids(&old), new.as_ref());
                    if was == Some(id) {
                        let lost = self.held(lost);
                        self.took(follow, id, worker_id, lost);
                    }
                }
                // The lists of both objects' models were published again,
                // notified or not: the new object's are owed above where the
                // follow took it.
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
                // The read is the one the follow owed, where it owed one.
                follow.unread = false;
            }
            Err(RecvError::Closed) => return false,
        }
        self.names_left(follow);
        follow.debug_assert_counts();
        // A host that states ids may have stated one of the event's worker
        // and taken it back before the ask: the read owed here ends with
        // the current ids.
        follow.unread |= membership && follow.stating;
        true
    }

    /// The registry knows `worker` as `object`, and its host names it `id`. Nothing is notified
    /// where the follow holds that worker under that id, nor where `replaced` and the id is
    /// unchanged. Else `id` joins, after any id held under `object` is let go
    /// ([`Self::unnamed`]: a leave, or its models wait while another worker is held under it).
    ///
    /// # Invariants
    ///
    /// - Another worker under a held `object` with no replacement event is that worker's next
    ///   life, heard before the earlier one's removal or found by a whole read.
    /// - Where another worker is held under `id`, this one is the id's next life too: a leave of
    ///   `id` comes before its join, so the stages keep nothing of the earlier life.
    /// - A join that no leave came before has the records forget the id first: the worker
    ///   inherits no sent prefixes of a life the channel dropped whole.
    /// - Its models are asked once, before the notification, under their own catch: kept for a
    ///   whole read, and owed a fill under lists ([`Self::owes`]). A panic costs those alone.
    /// - Its own model is asked under its own catch: after a panic it is counted under no model.
    fn stands(
        &self,
        follow: &mut Follow,
        object: ObjectId,
        worker: &Arc<dyn Worker>,
        id: WorkerId,
        replaced: bool,
    ) {
        let models = self.held(|| worker_model_ids(worker));
        // Its lists were published again, or were found by a whole read
        // and may be ones the task did not ask yet.
        if self.lists.get().is_some() {
            follow.owed.extend(models.iter().flatten().cloned());
        }
        let keeps_loads = self.document.load().spec.engine().keeps_loads();
        let first = self.held(|| Box::from(worker.model_id()));
        // Built before the count: a panic of the object's code here
        // leaves the follow's count as it was.
        let record = Held::of(id, worker, models, first, keeps_loads);
        let new_addr = record.joined.as_ref().map(|j| j.address.clone());
        // A worker found as it was held states what it stated: its count
        // is unchanged.
        let held = follow.workers.get(&object);
        let counted = held.is_some_and(|was| was.first == record.first);
        if !counted {
            follow.states(record.first.as_deref(), true);
        }
        let previous = follow.workers.insert(object.clone(), record);
        if let Some(was) = &previous {
            follow.unindex_address(&object, was.joined.as_ref());
        }
        if let Some(addr) = new_addr {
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

    /// The worker the registry knew as `object` is gone: a leave of its held id, or while
    /// another worker is held under that id, its models wait ([`Self::unnamed`]). Nothing where
    /// the follow held none. A removal names the object it removed: where the follow holds
    /// another life under `object`, the removal is of an earlier one and notifies nothing.
    /// A whole read names none.
    fn gone(&self, follow: &mut Follow, object: &ObjectId, removed: Option<&Arc<dyn Worker>>) {
        let earlier = |held: &Held| removed.is_some_and(|removed| !held.is(removed));
        if follow.workers.get(object).is_some_and(earlier) {
            return;
        }
        if let Some(was) = follow.workers.remove(object) {
            follow.unindex_address(object, was.joined.as_ref());
            follow.untold.remove(object);
            follow.states(was.first.as_deref(), false);
            self.unnamed(follow, was.id, was.models);
        }
    }

    /// One worker fewer is held under `was`, one that named `named` when taken: a leave of the
    /// id once no worker is held under it. While another is, no leave: the models wait, and the
    /// id left those no worker still held under it names ([`Self::names_left`]). Nothing waits
    /// where the follow kept no models of the worker.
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

    /// A worker held under `id`, known to the registry as `own`, no longer serves `lost`, by a
    /// replacement heard or found. Unless `lost` is an empty list the records of sent prefixes
    /// forget `id`, whatever another worker under it names: what it was sent may be this one's.
    /// The models wait for [`Self::names_left`]. `None` (a panic at the ask, or no models kept)
    /// is a loss no notification can name: the records forget the id and the stages hear nothing.
    fn took(&self, follow: &mut Follow, id: WorkerId, own: ObjectId, lost: Option<Vec<String>>) {
        if lost.as_ref().is_none_or(|lost| !lost.is_empty()) {
            self.affinity.forget(id);
        }
        let lost = lost.filter(|lost| !lost.is_empty());
        follow.lost.extend(lost.map(|lost| (id, Some(own), lost)));
    }

    /// Notifies the stages of the models each id left ([`Membership::Left`], one per id), as
    /// [`Follow::left`] answers. An event calls it once its leaves and joins are notified, and
    /// a whole read before the current ids, so a worker is judged against the records as the
    /// event or the read leaves them, in whatever order a read visits the workers. A change of
    /// id notifies the models the old id left after the new id's join.
    fn names_left(&self, follow: &mut Follow) {
        for (id, models) in follow.left() {
            self.tell(&Membership::Left {
                id,
                models: &models,
            });
        }
    }

    /// Reads the registry whole and notifies the stages of what the follow does not hold as it
    /// is: held workers no longer registered first ([`Self::gone`]), then each registered one,
    /// then the models ids left ([`Self::names_left`]), last the current ids
    /// ([`Membership::Snapshot`]). The host is asked of every worker before the first of these.
    ///
    /// # Invariants
    ///
    /// - A worker under a held registry id is the one held where it is the object held or keeps
    ///   its state, else its next life: so is one with no state replaced in dropped events.
    /// - One that keeps its state, replaced by an object that no longer serves a model the held
    ///   object named, has the records forget its id and the stages hear the models the id left.
    /// - Only the models named when taken are judged: one gained in place since is not, and one
    ///   dropped in place since is notified here, where the replacement's event would not.
    /// - At the snapshot a stage drops what requests left under a worker the channel dropped
    ///   whole, and the records forget every id not in it ([`super::overlap::Affinity::keep`]).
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
            // Another object of the held life with no replacement heard: judged by the models
            // it was held with, through `Self::took` as in the event's arm. A panic, or no
            // models kept, is a lost model no notification can name.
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
