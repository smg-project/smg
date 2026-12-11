//! The engine follows its host's worker registry.
//!
//! A host hands the engine its registry once
//! ([`InProcess::set_registry`], whose doc is the rule a host reads).
//! The engine's own task ([`InProcess::run`]) then reads the registry's
//! events and tells the document's stages a worker that joined and a
//! worker that was removed, as a host did by hand
//! ([`InProcess::joined`], [`InProcess::forget`]).
//!
//! A worker is told under the id its host states of it
//! ([`Members::facts_of`], [`FixedFacts::id_or`]). The follow keeps the id
//! it told each worker as joined under, by the registry's own id of the
//! worker ([`Follow`]): a leave names the id told at the join, and the
//! host is not asked of a worker that is gone. Beside the id it keeps weak
//! pointers to the worker's object and to its state: each event carries
//! the object it speaks of, and the follow reads by them which life of the
//! registry's id the event is of. A replacement inherits its worker's
//! state, and a registration builds its own.
//!
//! The events are a broadcast, and a reader that falls behind loses the
//! oldest. So the follow reads the registry whole at its start and where
//! the channel says it dropped events: each worker it holds that stands no
//! more is told as at its removal, then each worker that stands as at its
//! registration or its replacement. Last the stages are told the ids that
//! stand: a worker whose whole life the channel dropped is in neither
//! list, and a stage drops there what requests left under it. The records
//! of sent prefixes forget there every id that is not among them, and an
//! id at its join, so a worker inherits nothing of a life the channel
//! dropped.
//!
//! A new document's stages are told the workers that stand by the call
//! that puts it in force, on its caller's thread ([`InProcess::apply`]):
//! each as joined, then the ids that stand. The follow owes a whole read
//! behind it, at the task's next upkeep. It tells nothing of a worker it
//! holds as it stands, and writes again what a telling of load reports
//! reads of each, by the new document's stages.
//!
//! The events the channel kept come behind that read and may be older than
//! it, and a registry can say a registration ahead of the removal it
//! follows. So a removal tells a leave only where it names the worker the
//! follow holds under the registry's id: the removal of an earlier worker,
//! heard behind a read or a registration that found the next one, tells
//! nothing. A removal tells an id as left only once the follow holds no
//! worker under it. A worker registered under an id that another worker is
//! held under is the id's next life: a leave and a join of the id, while
//! the earlier worker is still held. So is another worker registered, or
//! found by a whole read, under a registry id the follow holds.
//!
//! A channel that closed takes nothing the follow holds. The follow
//! subscribes again at the task's next upkeep and reads the registry whole
//! behind it, so a worker that stood through the gap is not told again.
//!
//! A host that states ids of its own can state one of a worker and take
//! it back ahead of the follow's ask, and the word then names another id.
//! From the first ask such a host answers with an id, the follow reads the
//! registry whole at the task's next upkeep behind every registration,
//! replacement and removal: the read ends with the ids that stand.
//!
//! A panic of the host's own code at a word is held and counted
//! ([`InProcess::upkeep_faults`]). The word is lost, so the follow reads
//! the registry whole again at the task's next upkeep.

use std::{
    cell::Cell,
    fmt,
    future::pending,
    mem, ptr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, Weak,
    },
    time::Instant,
};

use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::{
    identity::basic::Worker,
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
        records::{requires_active_usage, stated_rank, stated_ranks, stated_role, worker_id},
        view::{FixedFacts, Role, WorkerId},
    },
    stages::Lifecycle,
    tracking::lease::Membership,
};

/// A host's worker registry, as far as the engine follows it: its events,
/// the workers that stand, and what the host says of a worker beside its
/// object. The worker crate's registry is one, of a host that states no id
/// of its own.
///
/// The engine's own task calls all three. A call that waits holds back the
/// task's other work: the upkeep, and the newest load snapshot. A call
/// that puts a new document in force asks the last two on its caller's
/// thread ([`InProcess::apply`]), under the lock a change of membership
/// is told under: neither may call [`InProcess::forget`],
/// [`InProcess::joined`] or [`InProcess::apply`].
///
/// The follow knows one life of a worker by the object an event or
/// [`Self::standing`] hands it, and by the state that object keeps
/// ([`Worker::runtime_state`]). A host that wraps a worker in another
/// object before it hands it on must hand on that state: else a removal
/// is read as an earlier life's and tells no leave, and each whole read
/// tells every worker a leave and a join. A replacement is read by its
/// object alone: it tells something only where its `old` is the object
/// the follow was handed of the worker. A host that wraps each event
/// anew so has every replacement tell nothing, and an id a replacement
/// changes is told at the next whole read alone. A registry registers a
/// new object at each registration: an object it removed and registers
/// again is read as the life that was removed.
pub trait Members: Send + Sync {
    /// A subscription to the registry's events from this call on.
    fn events(&self) -> Receiver<WorkerEvent>;

    /// Every worker that stands, whatever its status, with the registry's
    /// own id of it.
    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)>;

    /// What the host says of `worker` beside its object: what it lends
    /// of the worker with each list that holds it
    /// ([`LentList::facts`](crate::engine::LentList::facts)). The follow reads
    /// the worker's id of it ([`FixedFacts::id_or`]), so the stages are
    /// told a worker under the id its lists name it by. The default says
    /// nothing: the id is the fingerprint of the worker's address. An id
    /// the host's lists name that this states of no standing worker is in
    /// no whole read's snapshot: the stages drop what they keep under it,
    /// a ring or a bucket fences it for a while, and the records of sent
    /// prefixes forget it.
    ///
    /// Asked on the engine's task, some time behind the registry's write:
    /// the host may have replaced the object since. A host that keeps a
    /// worker's id with its object answers of the object it is asked of,
    /// and each replacement is then told under its own id. A host that
    /// keeps the id by the worker's address answers of the worker that
    /// stands there. An id that stood only between two replacements heard
    /// together is then told to no stage. So is an id stated of a worker
    /// and taken back ahead of the word of its registration or its
    /// removal. The follow knows a host as one that states ids from the
    /// first ask this answers with one. From then on every registration,
    /// replacement and removal owes a whole read at the task's next
    /// upkeep, and its snapshot drops what requests left under such an id
    /// ([`InProcess::set_registry`]). Ahead of that first answer, what
    /// requests left under an id taken back waits for the next whole read.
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
/// and whether the engine's task owes a whole read of it: a new document
/// was put in force since its last one ([`InProcess::apply`]).
#[derive(Default)]
pub(super) struct Handed(OnceLock<Arc<dyn Members>>, AtomicBool);

impl Handed {
    /// The registry the host handed: none until it hands one.
    pub(super) fn get(&self) -> Option<&Arc<dyn Members>> {
        self.0.get()
    }

    /// The ids of the workers that stand in the handed registry, each as
    /// its host states it: what a new document's stages are told ahead of
    /// its first decision. None where no registry was handed.
    pub(super) fn standing_ids(&self) -> Option<Vec<WorkerId>> {
        let registry = self.get()?;
        let id = |(_, worker): (_, Arc<dyn Worker>)| {
            registry.facts_of(&worker).id_or(worker_id(worker.as_ref()))
        };
        Some(registry.standing().into_iter().map(id).collect())
    }

    /// A new document is in force: the task reads the registry whole at
    /// its next step. The word publishes the document stored ahead of it:
    /// a task that takes the word loads that document or a later one.
    pub(super) fn owe_read(&self) {
        self.1.store(true, Ordering::Release);
    }

    /// Whether a whole read is owed. The answer takes the word back.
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

/// The model ids of `held` that `worker` answers to no more, in the order
/// of `held`. One read of its cards strikes each held id a card answers
/// to, by its id or by an alias, and an id no card answers is lost. A
/// worker that lists no card is asked for each id
/// ([`Worker::supports_model`]): one that answers to every name keeps them
/// all, and one built with an empty list keeps none.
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

/// What the follow told of one worker: the id it told the worker as joined
/// under, the worker's object, and the state the object keeps
/// ([`Worker::runtime_state`]). The pointers are weak ones: each names
/// what it points at, and keeps its address from another's use while the
/// follow holds it.
struct Held {
    id: WorkerId,
    object: Weak<dyn Worker>,
    state: Option<Weak<WorkerRuntime>>,
    /// The model ids the object named where the follow took it, none
    /// where its code panicked at the ask: a whole read that finds another
    /// object of this life judges that one by them ([`lost_models`]). A
    /// model the object's cards gained in place since is not among them,
    /// and is not asked.
    models: Option<Vec<String>>,
    /// The model the object stated as its own where the follow took it
    /// ([`Worker::model_id`]), as the follow counts it ([`Follow::stated`]):
    /// none where its code panicked at the ask.
    first: Option<Box<str>>,
    /// What a telling of load reports reads of the worker: none where the
    /// document has no stage that keeps them, and nothing is read for it.
    joined: Option<Joined>,
}

/// What a telling of load reports reads of a joined worker
/// ([`Follow::joined`]): its address, and its role, its rank and how many
/// ranks it stands for, as a list's record states them. Read off the
/// worker's object where the follow takes
/// it, at the word of its join and again at a replacement and at a whole
/// read. So a telling reads through no pointer the follow keeps: a host
/// may hand the follow an object it keeps no longer than the call.
#[derive(Debug)]
pub(super) struct Joined {
    pub(super) address: Box<str>,
    pub(super) role: Role,
    pub(super) dp_rank: u16,
    /// How many ranks the worker object stands for ([`stated_ranks`]): a
    /// report of several rows is told its named values where it lists
    /// that many.
    pub(super) ranks: usize,
    /// Whether this worker's runtime requires explicit `active_token_usage`
    /// to price active KV tokens (`records::requires_active_usage`).
    pub(super) require_active_usage: bool,
    /// The sample instant of the report the stages were told last of this
    /// record: none until its first.
    pub(super) told_at: Cell<Option<Instant>>,
}

impl Joined {
    fn of(worker: &dyn Worker) -> Self {
        let metadata = worker.metadata();
        let spec = &metadata.spec;
        Self {
            address: worker.url().into(),
            role: stated_role(spec),
            dp_rank: stated_rank(spec),
            ranks: stated_ranks(spec),
            require_active_usage: requires_active_usage(spec),
            told_at: Cell::new(None),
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

/// The models one worker named under an id and names no more
/// ([`Follow::lost`]): the id, the models, and the registry's id of the
/// worker where a replacement took them. That worker's record is the one
/// asked where the id holds no other ([`Follow::left`]).
type Lost = (WorkerId, Option<ObjectId>, Vec<String>);

/// The engine's follow of its host's registry: the registry, the
/// subscription, and what it told of each worker, by the registry's own id
/// of the worker. Of a worker it keeps weak pointers alone: the registry
/// holds the workers.
pub(super) struct Follow {
    registry: Arc<dyn Members>,
    /// The subscription. None at the follow's start and behind a channel
    /// that closed, until the task's next upkeep takes one.
    events: Option<Receiver<WorkerEvent>>,
    told: FxHashMap<ObjectId, Held>,
    /// How many workers the follow holds under each id it told: the ids
    /// that stand.
    under: FxHashMap<WorkerId, u32>,
    /// How many workers the follow holds stated each model as their own
    /// ([`Held::first`]). A list keeps its record of sent prefixes under
    /// a model its first worker lists, its own or one behind it by the id
    /// of its card: a record under a model that is not here may be one no
    /// list reads again, and the upkeep asks the registry of it
    /// ([`InProcess::follow_registry`]).
    stated: FxHashMap<Box<str>, u32>,
    /// Whether the follow owes a whole read of the registry at the task's
    /// next upkeep: at its start, behind a channel that closed, behind a
    /// word lost to a panic of the host's own code, and behind a word of
    /// membership of a host that states ids.
    unread: bool,
    /// Whether the last upkeep owed a whole read and did not make it: the
    /// host's own code panicked in the subscription or in the read. The
    /// next upkeep says so ([`InProcess::follow_registry`]).
    late: bool,
    /// Whether the host stated an id of a worker at any ask so far. Such a
    /// host can state an id and take it back between the registry's write
    /// and the follow's ask.
    stating: bool,
    /// The models whose lists are owed a fill ahead of their requests
    /// ([`InProcess::set_lists`]): those the workers of the words heard
    /// since the last fill serve. Empty under an engine handed no lists.
    owed: Vec<String>,
    /// Whether every list that stood was owed a fill since the program
    /// handed its lists: by a whole read, or by the upkeep that found them
    /// handed. A program may hand its lists behind the task's first poll.
    filling: bool,
    /// The workers the upkeep's last ask of the registry found listing a
    /// record's model by a card, each with that model. A record no table
    /// holds, under a model no worker states as its own, stays while that
    /// worker lists the model: the upkeep asks that worker alone, so a card
    /// it drops in place is read there ([`InProcess::follow_registry`]).
    /// Emptied at each word of membership and at a whole read, which may
    /// take the worker out of the registry.
    listing: Vec<(Box<str>, Weak<dyn Worker>)>,
    /// The models workers lost under their ids, by a replacement, a
    /// removal or another id, until the leaves and joins of the word or
    /// the whole read at hand are told ([`Self::left`]). The follow keeps
    /// them, not the call: what a read found ahead of a panic of the
    /// host's code is answered behind the next word or read.
    lost: Vec<Lost>,
}

impl Follow {
    /// The id the stages are told `worker` under: the one its host states,
    /// or the fingerprint of its address. A host that states one is known
    /// from here on as one that states ids.
    fn id_of(&mut self, worker: &Arc<dyn Worker>) -> WorkerId {
        let facts = self.registry.facts_of(worker);
        self.stating |= facts.id.is_some();
        facts.id_or(worker_id(worker.as_ref()))
    }

    /// The workers the task told the stages as joined, each with the id of
    /// its join and what a telling of load reports reads of it: those the
    /// follow holds alone under their id. While it holds two workers under
    /// one id, the id's next life ahead of the earlier one's removal, it
    /// names neither: nothing says which of the two the id is now.
    pub(super) fn joined(&self) -> impl Iterator<Item = (WorkerId, &Joined)> + '_ {
        let alone = |held: &&Held| self.under.get(&held.id) == Some(&1);
        let held = self.told.values().filter(alone);
        held.filter_map(|held| Some((held.id, held.joined.as_ref()?)))
    }

    /// The models each id left, of those its workers lost
    /// ([`Self::lost`]): one answer an id, in the ids' order, and the list
    /// is emptied. An id serves a model while a worker held under it names
    /// the model. So it left the models lost that no worker held under it
    /// names, as the records stand at the call: its caller asks once the
    /// leaves and joins of a word or of a whole read are told. The worker
    /// that lost them is asked like any other, by its record as it stands:
    /// a loss kept from a read that did not end is told no more once a
    /// later object of that worker names the model again. An id the follow
    /// holds no worker under is answered nothing: its leave told the
    /// stages all.
    ///
    /// A worker is judged by the model ids it named where the follow took
    /// it ([`Held::models`]): the ids of its cards, or the model it states
    /// where it lists none. One that answers to a model by an alias alone
    /// is not seen to name it. One the follow keeps no models of, its code
    /// having panicked at the ask, names none. A worker of every role is
    /// asked.
    ///
    /// The workers held are walked for an id that holds a worker beside
    /// the one that lost the models, and for no other. An id of one worker
    /// asks that worker's record alone, so a whole read over ids of one
    /// worker each walks none.
    fn left(&mut self) -> Vec<(WorkerId, Vec<String>)> {
        let mut rows = mem::take(&mut self.lost);
        // The losses of an id's workers stand together, in the order kept.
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
            let own = own.and_then(|own| self.told.get(&own));
            match own.filter(|own| held == 1 && own.id == id) {
                Some(alone) => ask(alone),
                None => {
                    let under = self.told.values().filter(|worker| worker.id == id);
                    under.for_each(ask);
                }
            }
            match left.last_mut().filter(|(told, _)| *told == id) {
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

    /// One worker more that the follow holds states `model` as its own
    /// (`stands`), or one fewer. Nothing for a worker whose code panicked
    /// at the ask.
    fn states(&mut self, model: Option<&str>, stands: bool) {
        let Some(model) = model else {
            return;
        };
        match self.stated.get_mut(model) {
            Some(workers) if stands => *workers += 1,
            Some(workers) if *workers > 1 => *workers -= 1,
            Some(_) => {
                self.stated.remove(model);
            }
            None if stands => {
                self.stated.insert(model.into(), 1);
            }
            None => {}
        }
    }

    /// How many words stand on the subscription, the dropped ones counted.
    fn waiting(&self) -> usize {
        self.events.as_ref().map_or(0, Receiver::len)
    }

    /// The registry's next word, where one stands ready on the
    /// subscription.
    fn ready(&mut self) -> Option<Result<WorkerEvent, RecvError>> {
        match self.events.as_mut()?.try_recv() {
            Ok(word) => Some(Ok(word)),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Lagged(lost)) => Some(Err(RecvError::Lagged(lost))),
            Err(TryRecvError::Closed) => Some(Err(RecvError::Closed)),
        }
    }
}

/// The registry's next word on the follow's subscription. Never ready
/// while the engine follows none, or its follow holds no subscription.
pub(super) async fn next(follow: Option<&mut Follow>) -> Result<WorkerEvent, RecvError> {
    match follow.and_then(|follow| follow.events.as_mut()) {
        Some(events) => events.recv().await,
        None => pending().await,
    }
}

impl InProcess {
    /// Hands the engine its host's worker registry, once, at the host's
    /// start. A later call is ignored.
    ///
    /// The engine's task follows it ([`Self::run`]) and tells the
    /// document's stages a worker that joined or was removed, so the host
    /// calls neither [`Self::joined`] nor [`Self::forget`]. A worker is
    /// told under the id the host states of it ([`Members::facts_of`]),
    /// which is the id a list's records name it by:
    ///
    /// | The registry's event | The stages are told |
    /// |---|---|
    /// | `Registered` | a join |
    /// | `Removed` | a leave, under the id told at the worker's join. Where another worker is held under that id, no leave: the models the id left with this one |
    /// | `Replaced` | nothing where the host states the id told of the new object and that object serves every model of the old one: the worker stands, with what the stages keep for it. Where the new object serves one of those models no more, the models its id left ([`Membership::Left`]): those no other worker held under the id names. Where the host states another id, a leave of the id told and a join of the new one; where another worker is held under the id told, no leave of it: the models it left with this one. Nothing of an object the follow does not hold |
    /// | `StatusChanged` | nothing: a decision reads a worker's status on its object |
    ///
    /// A worker removed and another registered at its address come as a
    /// `Removed` and a `Registered`: a leave, then a join. The records of
    /// sent prefixes forget the worker's id at a leave, at a join no leave
    /// came ahead of, at a replacement that takes a model from the worker,
    /// at each word of a model its id left, and behind a whole read where
    /// it stands no more. A record under a model that no worker that
    /// stands states as its own ([`Worker::model_id`]) or lists by the id
    /// of a card leaves with its places at the task's upkeep, once no
    /// list's table holds it. The session table is told nothing, as at
    /// the two calls.
    ///
    /// An id names one worker. A worker registered under an id that
    /// another worker is held under is read as the id's next life: a leave
    /// and a join of the id, and the earlier worker's removal then tells
    /// no leave. So is another worker registered under the registry's own
    /// id of a worker that is held. A registry can say a registration
    /// ahead of the removal it follows, and a removal tells a leave only
    /// of the worker the follow holds. A worker is the one held where it
    /// is the object held or keeps its state, which a replacement inherits
    /// and a registration builds anew ([`Worker::runtime_state`]).
    ///
    /// While the follow holds two workers under one id, the id serves the
    /// models either named when the follow took it ([`worker_model_ids`]:
    /// the ids of its cards, so one that answers to a model by an alias
    /// alone names none). The stages are told a model left once neither
    /// names it, behind the leaves and joins of the registry's word: at a
    /// replacement that takes it from one where the other names no such
    /// model, and at the removal of the one that alone named it, or at
    /// another id its host gives that one. The records of sent prefixes
    /// forget the id at each such replacement all the same: what the id
    /// was sent may be that worker's. They forget it at the word of such
    /// a removal or of another id too, in every model's record: the
    /// engine forgets an id at each word of a model that left.
    ///
    /// The events are a broadcast, and a reader that falls behind loses
    /// the oldest: the task then reads the registry whole and tells what
    /// changed, and last the ids that stand ([`Membership::Snapshot`]),
    /// so a stage keeps nothing of a worker whose whole life the channel
    /// dropped. A worker that keeps no state and was replaced inside the
    /// dropped events is told there as its next life. Of one that keeps
    /// its state the read tells the models the id left, judged by the
    /// models the worker named where the follow took it. It reads whole
    /// at its next upkeep behind every registration, replacement and
    /// removal of a host that states ids too: such a host may have stated
    /// an id of a worker and taken it back ahead of the word, and the read
    /// drops what requests left under it. It does the same behind a
    /// channel that closed, on another
    /// subscription, once a second for as long as the host hands a closed
    /// one. The engine keeps the registry for as long as it stands, and
    /// reads it off a request's path alone.
    pub fn set_registry(&self, registry: Arc<dyn Members>) {
        // The first hand-over stands.
        drop(self.members.0.set(registry));
    }

    /// The follow's part of the task's upkeep. It starts the follow of the
    /// registry the host handed, where the task follows none yet. It takes
    /// a subscription where the follow holds none: at its start, and
    /// behind a channel that closed. Then it reads the registry whole
    /// where the follow owes a read: the subscription stands ahead of the
    /// read, so a worker that changes during the read is heard behind it.
    /// A panic of the host's own code in either step is held and counted
    /// ([`Self::upkeep_faults`]), and the step is owed again at the next
    /// upkeep. Last it pays the fills the follow owes ([`Self::fill_owed`]),
    /// with words still standing: those a whole read owed, those of words
    /// that never stood alone on the subscription, and, where the program
    /// handed its lists behind the whole read, those of every list that
    /// stands. Then the records of sent prefixes that no list reads again
    /// leave with their places. The follow's count names them: a record no
    /// table holds, under a model none of the workers it holds stated as
    /// its own ([`super::overlap::Affinity::unstated`]). The count can run
    /// short of the registry, by a word not heard yet, a worker whose code
    /// panicked at its take or a model a worker lists behind its own, so
    /// the registry is asked where a record is named, and there alone: a
    /// record leaves where no worker that stands states its model or lists
    /// it by the id of a card, and no table took it during the ask
    /// ([`super::overlap::Affinity::let_go`]). A panic of the host's own
    /// code in the ask is held and counted, and every record stays. It
    /// answers whether the upkeep before this one owed a whole read and
    /// did not make it.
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
                    told: FxHashMap::default(),
                    under: FxHashMap::default(),
                    stated: FxHashMap::default(),
                    unread: true,
                    late: false,
                    stating: false,
                    owed: Vec::new(),
                    filling: false,
                    listing: Vec::new(),
                    lost: Vec::new(),
                })
            }
        };
        follow.unread |= self.members.owed();
        if follow.events.is_none() {
            follow.events = self.held(|| follow.registry.events());
        }
        // Read ahead of the whole read: lists handed during it are found
        // handed at the next upkeep.
        let handed = self.lists.get().is_some();
        let mut read = false;
        if follow.unread && follow.events.is_some() {
            read = self.held(|| self.read_whole(follow)).is_some();
            follow.unread = !read;
        }
        // The upkeep before this one owed a whole read and did not make it:
        // the load reports wait for this answer. A read the host fails
        // again writes no record of a worker it read, as the host is asked
        // of every worker ahead of the first write. So the telling behind
        // it tells the workers whose record a word of the subscription
        // wrote since the snapshot at hand, and no other. That is a worker
        // that joined, and one the follow held whose record a registration
        // or a replacement wrote again.
        let again = follow.late;
        follow.late = follow.unread;
        // The program handed its lists since the follow last owed every
        // list that stands: a whole read owed them, and else they are owed
        // here, once.
        if handed && !follow.filling {
            let owed = read || self.held(|| self.owes_standing(follow)).is_some();
            follow.filling = owed;
        }
        // What the whole read owes, and what words left owed that never
        // stood alone on the subscription.
        self.fill_owed(follow);
        let mut unstated = self
            .affinity
            .unstated(|model| follow.stated.contains_key(model));
        if !unstated.is_empty() {
            // The worker the last ask found listing a record's model is
            // asked first, alone, and the record stays while it lists the
            // model. Then each worker that stands is asked once, for its
            // first model and for the id of each card it lists (a list keeps
            // a model's record under the id of its first worker's card), and
            // no further where every record named has a worker that lists
            // its model.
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

    /// Every list that stands is owed a fill: the lists of each model a
    /// standing worker serves. The follow's upkeep asks for it once, where
    /// it finds the program's lists handed behind its whole read.
    fn owes_standing(&self, follow: &mut Follow) {
        for (_, worker) in follow.registry.standing() {
            self.owes(follow, &worker);
        }
    }

    /// Hears the words that stand ready on the follow's subscription,
    /// each as the task hears it ([`Self::heard`]), ahead of the task's
    /// next turn: at most as many as stood there when it began, so a
    /// registry that never pauses holds no caller. A telling of load
    /// reports asks for it first, so a report is told of a worker the
    /// stages were told as joined. It runs no step of the follow's upkeep
    /// ([`Self::follow_registry`]): a subscription the follow lacks, and a
    /// whole read it owes behind a channel that closed or a panic, wait for
    /// the next upkeep, however many snapshots come first. A word that says
    /// the channel dropped events reads the registry whole here, as at the
    /// task's own turn.
    pub(super) fn follow_so_far(&self, members: &mut Option<Follow>) {
        let ready = members.as_ref().map_or(0, Follow::waiting);
        for _ in 0..ready {
            let Some(word) = members.as_mut().and_then(Follow::ready) else {
                break;
            };
            self.heard(members.as_mut(), word);
        }
    }

    /// One word of the registry's channel, heard by the engine's task. A
    /// channel that closed takes nothing the follow holds: the follow lets
    /// the subscription go, and owes another and a whole read at the
    /// task's next upkeep. A panic of the host's own code at the word is
    /// held and counted ([`Self::upkeep_faults`]): the word is lost, so
    /// the follow owes a whole read then too. Behind the word the fills
    /// the follow owes are paid, once no further word stands ready
    /// ([`Self::fill_owed`]).
    pub(super) fn heard(&self, follow: Option<&mut Follow>, word: Result<WorkerEvent, RecvError>) {
        let Some(follow) = follow else {
            return;
        };
        match self.held(|| self.tells(follow, word)) {
            Some(true) => {}
            Some(false) => {
                follow.events = None;
                follow.unread = true;
            }
            None => follow.unread = true,
        }
        // The lists the word's worker stands in were published again. They
        // are filled once no further word stands ready: of words heard
        // together, each model's lists are asked once.
        if follow.waiting() == 0 {
            self.fill_owed(follow);
        }
    }

    /// The lists of the models `worker` serves were published again: under
    /// an engine handed its program's lists ([`Self::set_lists`]) they are
    /// owed a fill ahead of their requests. The worker's object names its
    /// models, by its cards of this minute. It is asked behind the word's
    /// telling and under a catch of its own: a panic of its code is held
    /// and counted ([`Self::upkeep_faults`]) and costs that worker's fills
    /// alone, so no stage loses a word for a fill. An object the follow
    /// takes is not asked here: [`Self::stands`] owes its lists by the one
    /// ask of its record.
    fn owes(&self, follow: &mut Follow, worker: &Arc<dyn Worker>) {
        if self.lists.get().is_none() {
            return;
        }
        if let Some(models) = self.held(|| worker_model_ids(worker)) {
            follow.owed.extend(models);
        }
    }

    /// Fills the cells the follow owes a fill. Each model owed is asked of
    /// the program once
    /// ([`ModelLists::lists_of`](crate::engine::in_process::lists::ModelLists::lists_of)),
    /// and each list the program hands is asked its value under the
    /// engine's document ([`Self::members_of`]), which fills a cell that
    /// holds none.
    ///
    /// Each list's fill runs under a catch of its own. A list refused for
    /// its facts is held and counted ([`Self::upkeep_faults`]) and costs
    /// its own fill alone: the refusal does not unwind into the program's
    /// code, which goes on to its next list. Each model's ask runs under a
    /// catch too: a panic of the program's own code costs the lists of
    /// that model it had not handed, and no other model's. What the follow
    /// told stands as it was told.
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

    /// Tells the document's stages one word of the registry's channel, by
    /// the rule of this file. Whether the channel still stands.
    fn tells(&self, follow: &mut Follow, word: Result<WorkerEvent, RecvError>) -> bool {
        let membership = matches!(
            word,
            Ok(WorkerEvent::Registered { .. }
                | WorkerEvent::Replaced { .. }
                | WorkerEvent::Removed { .. })
        );
        // A word of membership may take the worker the last ask found
        // listing a model out of the registry: the next upkeep asks anew.
        if membership {
            follow.listing.clear();
        }
        match word {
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
                // removal was heard ahead: it tells nothing.
                let held = follow.told.get(&worker_id);
                let takes = held.is_some_and(|held| held.holds(&old));
                if takes {
                    let was = held.map(|held| held.id);
                    let id = follow.id_of(&new);
                    self.stands(follow, worker_id.clone(), &new, id, true);
                    // A worker that stands under its id and serves one of
                    // its models no more: the records forget the id, and
                    // the models wait for the stages' word (`Self::took`).
                    // A changed id was told above: the old id's leave and
                    // the new id's join, and where another worker stands
                    // under the old id, the models this one named wait in
                    // the leave's place. The objects are asked under a
                    // catch, and a panic of their code is read as a model
                    // lost that no word can name.
                    let lost = || lost_models(&worker_model_ids(&old), new.as_ref());
                    if was == Some(id) {
                        let lost = self.held(lost);
                        self.took(follow, id, worker_id, lost);
                    }
                }
                // The lists of both objects' models were published again,
                // told or not: the new object's are owed above where the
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
        // A host that states ids may have stated one of the word's worker
        // and taken it back ahead of the ask: the read owed here ends with
        // the ids that stand.
        follow.unread |= membership && follow.stating;
        true
    }

    /// The registry knows `worker` as `object`, and its host names it
    /// `id`. Nothing where the follow holds that worker under that id, and
    /// nothing where the registry says `worker` replaces the object held
    /// (`replaced`) and the id stands. Else a join of `id`, behind a leave
    /// of the id the follow held under `object`: another worker under a
    /// registry id that is held, with no word of a replacement, is the
    /// worker's next life, heard ahead of the earlier one's removal or
    /// found by a whole read. Where another worker is held under `id`,
    /// this one is the id's next life too: a leave of `id` comes ahead of
    /// its join, so the stages keep nothing of the earlier life. Where
    /// the host names the worker another id and another worker stands
    /// under the one it held, that id is told no leave: the models this
    /// worker named wait for the stages' word ([`Self::unnamed`]).
    ///
    /// A join no leave comes ahead of starts with no sent prefixes all the
    /// same: the records forget the id first, so the worker inherits
    /// nothing of a life the channel dropped whole.
    ///
    /// The worker's object names its models once, ahead of the telling and
    /// under a catch of its own: the follow keeps them for a later whole
    /// read, and under an engine handed its program's lists the lists of
    /// those models are owed a fill, as [`Self::owes`] owes them. A panic
    /// of the object's code is held and counted ([`Self::upkeep_faults`])
    /// and costs the models kept and that worker's fills alone. The model
    /// it states as its own is asked under a catch of its own too: behind
    /// a panic there the follow counts the worker under no model.
    fn stands(
        &self,
        follow: &mut Follow,
        object: ObjectId,
        worker: &Arc<dyn Worker>,
        id: WorkerId,
        replaced: bool,
    ) {
        let models = self.held(|| worker_model_ids(worker));
        // Its lists were published again, or stand behind a whole read and
        // may be ones the task did not ask yet.
        if self.lists.get().is_some() {
            follow.owed.extend(models.iter().flatten().cloned());
        }
        let keeps_loads = self.document.load().spec.engine().keeps_loads();
        let first = self.held(|| Box::from(worker.model_id()));
        // Built ahead of the count: a panic of the object's code here
        // leaves the follow's count as it was.
        let record = Held::of(id, worker, models, first, keeps_loads);
        // A worker found as it was held states what it stated: its count
        // stands.
        let held = follow.told.get(&object);
        let counted = held.is_some_and(|was| was.first == record.first);
        if !counted {
            follow.states(record.first.as_deref(), true);
        }
        if let Some(was) = follow.told.insert(object, record) {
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

    /// The worker the registry knew as `object` stands no more: a leave of
    /// the id it was held under, and nothing where the follow held none. A
    /// removal names the object it removed (`removed`): where the follow
    /// holds a worker of another life under `object`, the removal is of an
    /// earlier life, and tells nothing. A whole read names none: what the
    /// follow holds and the read found no more is gone. Where another
    /// worker stands under the id, no leave of it: the models this worker
    /// named wait for the stages' word ([`Self::unnamed`]).
    fn gone(&self, follow: &mut Follow, object: &ObjectId, removed: Option<&Arc<dyn Worker>>) {
        let earlier = |held: &Held| removed.is_some_and(|removed| !held.is(removed));
        if follow.told.get(object).is_some_and(earlier) {
            return;
        }
        if let Some(was) = follow.told.remove(object) {
            follow.states(was.first.as_deref(), false);
            self.unnamed(follow, was.id, was.models);
        }
    }

    /// One worker fewer is held under `was`, one that named `named` where
    /// the follow took it: a leave of the id, once the follow holds no
    /// worker under it. While another stands under it, the id is told no
    /// leave, and the models wait for the stages' word: the id left those
    /// that no worker still held under it names ([`Self::names_left`]).
    /// Nothing waits where the follow kept no models of the worker.
    fn unnamed(&self, follow: &mut Follow, was: WorkerId, named: Option<Vec<String>>) {
        match follow.under.get_mut(&was) {
            Some(held) if *held > 1 => {
                *held -= 1;
                follow.lost.extend(named.map(|named| (was, None, named)));
            }
            _ => {
                follow.under.remove(&was);
                self.left(was);
            }
        }
    }

    /// A worker that stands under `id`, which the registry knows as `own`,
    /// serves `lost` no more, by a replacement told or found. The records
    /// of sent prefixes are kept by id, and what the id was sent may be
    /// this worker's: they forget the id here, whatever another worker
    /// under it names. The models wait for the stages' word
    /// ([`Self::names_left`]). `lost` is none where the objects' code
    /// panicked at the ask, or the follow kept no models of the worker: a
    /// model lost that no word can name, so the records forget the id and
    /// the stages hear nothing.
    fn took(&self, follow: &mut Follow, id: WorkerId, own: ObjectId, lost: Option<Vec<String>>) {
        if lost.as_ref().is_none_or(|lost| !lost.is_empty()) {
            self.affinity.forget(id);
        }
        let lost = lost.filter(|lost| !lost.is_empty());
        follow.lost.extend(lost.map(|lost| (id, Some(own), lost)));
    }

    /// Tells the stages the models each id left, one word an id
    /// ([`Membership::Left`]), by the follow's answer ([`Follow::left`]).
    /// A word of the registry asks it once its leaves and joins are told,
    /// and a whole read ahead of the ids that stand. So a worker is judged
    /// against the records as the word or the read leaves them, in
    /// whatever order a read visits the workers. A change of id tells the
    /// models the old id left behind the new id's join.
    fn names_left(&self, follow: &mut Follow) {
        for (id, models) in follow.left() {
            self.tell(&Membership::Left {
                id,
                models: &models,
            });
        }
    }

    /// Reads the registry whole and tells the stages what the follow does
    /// not hold as it stands: each worker held that stands no more first,
    /// then each worker that stands. Last it tells them the ids that stand
    /// ([`Membership::Snapshot`]): a worker whose whole life the channel
    /// dropped is in neither list, and a stage drops there what requests
    /// left under it. The records of sent prefixes forget every id that
    /// is not among them ([`super::overlap::Affinity::keep`]). A worker
    /// found under a
    /// registry id the follow holds is the worker held where it is the
    /// object held or keeps its state, and the worker's next life
    /// otherwise: a worker that keeps no state and was replaced inside the
    /// dropped events is told as a next life. Where one that keeps its
    /// state was replaced there by an object that serves a model of the
    /// object held no more, the records of sent prefixes forget its id,
    /// and the stages are told the models the id left
    /// ([`Self::names_left`]), ahead of the ids that stand. The models
    /// judged are those the object held named where the follow took it: a
    /// model its cards gained in place since is not judged, and one they
    /// dropped in place since is told here, where the replacement's own
    /// word would not tell it. The host is asked of every worker ahead of
    /// the first word.
    fn read_whole(&self, follow: &mut Follow) {
        follow.listing.clear();
        let standing = follow.registry.standing().into_iter();
        let stands: FxHashMap<ObjectId, (WorkerId, Arc<dyn Worker>)> = standing
            .map(|(object, worker)| (object, (follow.id_of(&worker), worker)))
            .collect();
        let held = follow.told.keys();
        let gone: Vec<ObjectId> = held
            .filter(|object| !stands.contains_key(*object))
            .cloned()
            .collect();
        for object in &gone {
            self.gone(follow, object, None);
        }
        for (object, (id, worker)) in stands {
            // Another object of the life held, with no word of its
            // replacement: the read found it ahead of the word, or the word
            // was dropped. It is asked for the models the worker was held
            // with, and they go the way of the word's arm (`Self::took`):
            // a panic is read as a model lost that no word can name, and
            // so is a worker the follow kept no models of.
            let found = |was: &&Held| was.id == id && !was.holds(&worker) && was.is(&worker);
            if let Some(was) = follow.told.get(&object).filter(found) {
                let asked = || Some(lost_models(was.models.as_ref()?, worker.as_ref()));
                let lost = self.held(asked).flatten();
                self.took(follow, id, object.clone(), lost);
            }
            self.stands(follow, object, &worker, id, false);
        }
        self.names_left(follow);
        let standing: Vec<WorkerId> = follow.under.keys().copied().collect();
        self.tell(&Membership::Snapshot(&standing));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/membership/tests/mod.rs"]
pub(super) mod tests;
