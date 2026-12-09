//! The holder of a replica's worker objects: every writer of a row writes
//! through it, and it writes the registry. A leader's door writes a row through
//! it, and the store follows that write ([`mod@write`]). A standby's applier
//! hands it each event of its leader's stream ([`mod@standby`]). On a
//! replica that leads an object's status leads its row's: a status is
//! written on the object, and the holder tells the store ([`mod@status`],
//! which says the lock order once). A host can
//! also ask it to build each object with the
//! thresholds its own load monitor judges overload by, and each card with
//! the host's own names for its model. A door reads the row
//! that stands off it ([`mod@read`]).
//!
//! A host that follows a controller is told every row, also one that
//! names another gateway as the one that dials it. Its watcher tells the
//! holder the host's own gateway ([`Objects::follow_as`]). The holder then
//! keeps its entry of such a row, which is the row's record, and puts no
//! object of it in the registry. So no list of the host holds a worker
//! the host cannot dial.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            AtomicBool, AtomicU32, AtomicU64,
            Ordering::{Acquire, Relaxed, Release},
        },
        Arc,
    },
    time::Instant,
};

use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use smg_worker::{
    connection::{engine::EngineConnector, http_client::WorkerHttpClientCache},
    health::{circuit_breaker::CircuitBreakerConfig, overload::OverloadThresholds},
    identity::basic::{BasicWorker, Worker},
    registry::{Generation, WorkerId as ObjectId, WorkerRegistry},
    worker::{HttpPoolConfig, WorkerStatus as ObjectStatus},
};
#[cfg(feature = "controller")]
use smg_worker::{registry::worker_model_ids, UNKNOWN_MODEL_ID};
use tracing::warn;

#[cfg(feature = "in-process")]
use super::found::{left_to_object, lends_images};
#[cfg(feature = "in-process")]
use super::members::{EncodeColumns, Members, MembersRing, Stated};
#[cfg(feature = "controller")]
use super::object::KV_ENGINE_ID_LABEL;
#[cfg(feature = "in-process")]
use super::object::{runtime, wire_number};
#[cfg(feature = "in-process")]
use super::reach::{ListReach, Reach};
#[cfg(feature = "controller")]
use super::sent_trees::SentTrees;
use super::{
    found::{as_built, engine_of, untold_engine_id},
    kv_tables::KvTables,
    membership_writer::RowRevision,
    object::{
        answers_http2, builder, dial_address, dials_http, external, status, takes_default,
        thresholds, unchecked,
    },
    remainder::RowRemainder,
    DISCOVERY,
};
#[cfg(feature = "controller")]
use crate::document::spec::ViewLists;
#[cfg(feature = "in-process")]
use crate::{
    document::spec::Pairing,
    engine::{
        DemandFacts, EncodeClasses, EncodeMember, FixedFacts, LentList, PartnerClasses, Role,
    },
    store::{
        encoding::EncodeOffer,
        pairing::{Member, PairClasses, PairingDescriptor},
    },
};
use crate::{
    engine::{framework::contained, view::WorkerId},
    store::{GatewayId, MemoryStore, Reachability, Registrant, WorkerFacts, WorkerRow},
    tracking::HostCount,
};

mod host_count;
mod read;
mod since;
mod standby;
mod status;
mod write;

use self::since::Since;

/// How a status write dates a row's word: [`Since::follow`] behind a write
/// of one status, [`Since::anew`] behind a cut laid whole.
type Dating = fn(&Since, ObjectStatus, Instant);

/// Says once a process that the host's own client cache built no client,
/// with the cause the cache returns. Every row asks that cache for the
/// same client, so a fleet of them is one fact. Each object that dials
/// over HTTP then keeps the worker crate's own client.
fn say_no_host_client(cause: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        warn!(
            cause,
            "the host's HTTP client for its workers was not built: each object that dials over \
             HTTP keeps the worker crate's own"
        );
    }
}

/// A row and the object that stands for it: four pointers. A copy names
/// the same remainder, the same object, the same count and the same word
/// of its status's time.
#[derive(Clone)]
struct Laid {
    /// What of the row the object does not hold as stated, with the row's
    /// id and the revision the object was built from.
    remainder: Arc<RowRemainder>,
    object: Arc<dyn Worker>,
    /// The handle of the count a lease on the row's worker steps: what a
    /// store's reader is answered for the row ([`Objects::count_of`]). It
    /// is the object's own count, made once where the object is laid
    /// ([`host_count::of`]). An object laid in another's place answers
    /// the standing object's until the registry's write returned
    /// ([`Objects::put`]).
    count: Arc<dyn HostCount>,
    /// Since when the object's status has stood at this replica: what a
    /// controller's read of the health slice tells. The holder dates it
    /// behind each status write of its own ([`Objects::date_status`]). An
    /// object laid in another's place keeps the standing object's word:
    /// the registry hands the status on, so nothing moved. No row of the
    /// store holds it.
    since: Arc<Since>,
}

/// What a host's controller reads the workers a request is held to by
/// ([`Objects::read_by`]).
#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldRows {
    /// The host states nothing of its workers: the list carries no facts.
    AsStated,
    /// One number for the rows of them all, and for no other worker of the
    /// list.
    Number(u32),
    /// No such number: no worker of the list is one the request is held
    /// to, a worker with no row, a row with no number, two numbers, or a
    /// registration's number that another worker of the list is read by
    /// too.
    NoNumber,
}

/// What a lent list's worker says of its row ([`Objects::row_lent`]).
#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowLent {
    /// The list lends no worker under the id.
    Absent,
    /// Another object stands for the row by now, or none: the row was
    /// written again behind the list, and is no more the row the list's
    /// pair classes were derived from.
    Moved,
    /// The revision of the row the lent object was built from.
    At(u64),
}

/// What a put does with the object that another row holds under the put's
/// URL: the old life of the row's key.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OldLife {
    /// It ends first, and the row's object is registered under a new id,
    /// on a running state of its own. A standby's restore is laid so, and
    /// every write that is no next life of its row's key.
    Ends,
    /// It stands until the registry's write lays the row's object in its
    /// place, with its running state. A key's next life is laid so, at a
    /// leader's write and at a follower's event: the requests that still
    /// run on the address count on, and its breaker stands. So is a
    /// watcher's snapshot laid: its host counts a request on its worker's
    /// address by a guard, whatever id its controller gives the row.
    HandsOn,
    /// [`Self::HandsOn`], and the registry admits the row's object anew in
    /// that same write: its probes are counted anew and it reads pending,
    /// unless a drain marks an object that another writer of the registry
    /// laid there: in the row's own place, or under a URL the holder held
    /// no entry for ([`Objects::put_beside`]). A next life that starts
    /// pending is laid so ([`Objects::put`]), at a write and at an event.
    /// So is every row that a watcher's snapshot lays and that reads
    /// pending as built, under another id or under its own
    /// ([`Objects::lay`]).
    HandsOnAnew,
}

/// What stands, by each of its keys.
#[derive(Default)]
struct Held {
    /// A row's object, by the row's id: the object's id in the registry,
    /// and what that object's entry holds. The two entries name one
    /// remainder and one object ([`Self::replace`] writes both). So a
    /// reader that asks this entry for the remainder or the object takes
    /// one lookup: the ranks' readers, a cut's compare, the lists' reader,
    /// the host count and the placing of a controller's answer. A read of
    /// a whole row (`Objects::row`), a
    /// status copy and a standby's kept instant still go by the object's
    /// id, in two lookups. Hashed as the store's table of rows is: a
    /// lease's booking reads it ([`Objects::count_of`]).
    ///
    /// The entry of a row its host does not dial stands alone
    /// ([`Objects::put_beside`]). Its id is the one the registry reserved
    /// for the row's URL, and the registry holds no object under it. The
    /// object in the entry is the row's record, as every entry's is.
    objects: FxHashMap<WorkerId, (ObjectId, Laid)>,
    /// An object's row, by the object's id in the registry.
    rows: HashMap<ObjectId, Laid>,
    /// A standing object's row, by the object itself: its place in memory
    /// ([`place_of`]). An entry stands exactly while the row's own entry
    /// holds that object, so no other object lives at that place meanwhile
    /// and the place names this very object. A reader that holds an object
    /// finds its row by one lookup of a word ([`Objects::row_standing`]):
    /// an object another was laid in the place of finds none.
    by_object: FxHashMap<usize, WorkerId>,
    /// The rows of each engine's ranks, by the address they dial: what
    /// routes a rank's batch on the engine's one events stream.
    ranks: HashMap<String, Vec<(u16, WorkerId)>>,
    /// The KV tables the host handed the holder, where it handed any. A
    /// row's lane there is made where its facts are stated and retired
    /// where the row leaves, inside this entry's lock: a lane stands
    /// exactly while a rank's batch can be routed to its row. The one lock
    /// order is this entry's, then the tables' own. Nothing of the tables
    /// calls the holder.
    tables: Option<Arc<KvTables>>,
    /// The host's trees of the prompts it sent, where it handed any. A
    /// row whose object ends is told to them by that object's address,
    /// inside this entry's lock: the trees queue the address under a lock
    /// of their own, the last in that order, and walk no tree in this
    /// turn. A row whose next life takes its object's place is told to
    /// nobody, unless that life left a list.
    #[cfg(feature = "controller")]
    sent: Option<Arc<SentTrees>>,
}

impl Held {
    /// State `row`'s place in the entry, where every lay states it: at a
    /// build, and where a row another maker made again is stated anew. The
    /// row's place among its engine's ranks moves with its facts: a row laid
    /// again leaves the rank its standing object dials. Its lane in the KV
    /// tables is made, kept or made again as the facts ask, in this turn.
    fn state(&mut self, row: &WorkerRow) {
        self.unrank(row.id);
        self.rank(row.id, &row.facts);
        if let Some(tables) = &self.tables {
            tables.member(row);
        }
    }

    /// `row` stands among its engine's ranks, by the facts it is laid from.
    fn rank(&mut self, row: WorkerId, facts: &WorkerFacts) {
        self.ranks
            .entry(dial_address(facts).to_owned())
            .or_default()
            .push((facts.dp_rank, row));
    }

    /// Take `row` out of its engine's ranks, by the address its standing
    /// object dials.
    fn unrank(&mut self, row: WorkerId) {
        let standing = self.objects.get(&row);
        let Some(address) = standing.map(|(_, laid)| engine_of(laid.object.as_ref())) else {
            return;
        };
        let Some(rows) = self.ranks.get_mut(address) else {
            return;
        };
        rows.retain(|&(_, ranked)| ranked != row);
        if rows.is_empty() {
            self.ranks.remove(address);
        }
    }

    /// Take the row `id` out of every table of the entry: its place among
    /// its engine's ranks, its object's id, and that object's
    /// own entry. Its lane in the KV tables goes with it, with the blocks
    /// it wrote. A row that leaves goes through here, at its object's end
    /// ([`Self::end`]) and where its next life takes its object's place.
    /// The trees are told nothing here: a next life laid in its object's
    /// place is no removal, and they keep what the address was sent.
    fn leave(&mut self, id: WorkerId) {
        // The rank first: it is found by the row's object.
        self.unrank(id);
        self.replace(id, None);
        if let Some(tables) = &self.tables {
            tables.forget(id);
        }
    }

    /// [`Self::leave`] for a row whose object ends: the trees are told the
    /// object's address first, and their next pass takes it out.
    fn end(&mut self, id: WorkerId) {
        // The trees first: the address is the standing object's.
        #[cfg(feature = "controller")]
        if let (Some(sent), Some((_, laid))) = (&self.sent, self.objects.get(&id)) {
            sent.left(laid.object.url());
        }
        self.leave(id);
    }

    /// Tell the trees the address of the row `id`'s object where `next`,
    /// the object of that row's next life, left a list that it stands in
    /// ([`Self::left_a_list`]), or where `stated`, the facts of the next
    /// life's row, move another fact of the old life's row than its
    /// models ([`moved_models_alone`]). Their next pass takes the address
    /// out, as at an end ([`Self::end`]). A request's places are read by
    /// such a fact: the worker's wires, who dials it, what it states for
    /// a hard demand. So a request that took the old life can find the
    /// next no place, and the address's entries would hide another
    /// worker's shorter match from it. An entry that holds no tree
    /// compares nothing.
    #[cfg(feature = "controller")]
    fn tell_a_list_left(&self, id: WorkerId, next: &Arc<dyn Worker>, stated: &WorkerFacts) {
        if let (Some(sent), Some((_, laid))) = (&self.sent, self.objects.get(&id)) {
            let old = laid.remainder.row_before(laid.object.as_ref());
            let left = Self::left_a_list(&laid.object, &old.facts.models, next);
            if left || !moved_models_alone(&old.facts, stated) {
                sent.left(laid.object.url());
            }
        }
    }

    /// Whether `next`, the object of a key's next life, left a list that
    /// `old`, its old life's object, stands in: its role moved, or the
    /// registry lists it under one of the old life's models no more.
    ///
    /// The old life's lists are the ones its registration wrote: the
    /// registry writes a worker's lists from its registration, and a
    /// refresh of the worker's cards moves none
    /// ([`RowRemainder::row_before`]). So they are read off `stated`, the
    /// models the old life's row stated, and not off the cards its object
    /// serves at that minute. A row that stated none stands under the
    /// model its object names of itself: its label's, or the wildcard.
    /// The next life is read by the rule the registry lists a worker by
    /// ([`worker_model_ids`]): the ids of its cards, and for a worker that
    /// lists no card the model its label states.
    ///
    /// The trees of sent prefixes are told such a next life as they are
    /// told an end: its entries in a list it left would name nobody and
    /// hide another worker's shorter match, since a tree's match answers
    /// the tenants of its deepest node alone. A next life that stands in
    /// every list of its old life, and states every other fact of its row
    /// as its old life did, is told to nobody and keeps what its address
    /// was sent.
    ///
    /// The wildcard's list is no model's ([`UNKNOWN_MODEL_ID`]): a worker
    /// that lists no card and states no model stands there, and a request
    /// that names the wildcard is decided over every worker. So an old
    /// life that stood there left no list by stating its first model: no
    /// entry of its address is read by a list it stands in no more.
    #[cfg(feature = "controller")]
    fn left_a_list(old: &Arc<dyn Worker>, stated: &[String], next: &Arc<dyn Worker>) -> bool {
        if old.worker_type() != next.worker_type() {
            return true;
        }
        let stands = worker_model_ids(next);
        let left =
            |model: &str| model != UNKNOWN_MODEL_ID && !stands.iter().any(|held| held == model);
        if stated.is_empty() {
            left(old.model_id())
        } else {
            stated.iter().any(|model| left(model))
        }
    }

    /// Replace what stands for `row`, every way: `laid` under its object's
    /// id, or nothing where the row leaves. The one writer of the three
    /// maps. The row's own entry takes the two pointers its object's
    /// entry holds. So a read by the row's id and a read by the object's
    /// id find one remainder and one object. Answers the entry the write
    /// took out.
    ///
    /// The object's own entry ([`Self::by_object`]) follows the row's: the
    /// entry of the object that stood for the row leaves ahead of the one
    /// that comes. A lay in a standing object's place writes the object
    /// that comes twice, and its entry stands behind both writes.
    fn replace(&mut self, row: WorkerId, laid: Option<(ObjectId, Laid)>) -> Option<Laid> {
        let Some((id, laid)) = laid else {
            let (id, stood) = self.objects.remove(&row)?;
            self.by_object.remove(&place_of(&stood.object));
            return self.rows.remove(&id);
        };
        let stood = self.objects.insert(row, (id.clone(), laid.clone()));
        if let Some((_, stood)) = &stood {
            self.by_object.remove(&place_of(&stood.object));
        }
        let other = self.by_object.insert(place_of(&laid.object), row);
        debug_assert!(other.is_none(), "one object stands for one row");
        self.rows.insert(id, laid)
    }
}

/// An object's place in memory, as a word: what names this very object
/// among the objects that live ([`Held::by_object`]).
fn place_of(object: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(object).cast::<()>().addr()
}

/// Whether `next`, the facts of a key's next life, state the worker that
/// `old`, its old life's, stated with nothing moved but its models. Any
/// other fact of a row can be one that a request's places are read by, so
/// each is held equal ([`WorkerFacts::alike_but_models`]): the role, the
/// wires, who dials the worker, what it states for a hard demand, its
/// labels. The incarnation is the life's own number, and no part of the
/// question. Nothing is copied here: the holder's turn waits for it.
///
/// The labels are compared as an object holds them. A KV transfer engine
/// id that states a value is no label of its object, which keeps it as a
/// field of its own. It is a health loop's word behind a registration: a
/// next life takes its own labels whole, and its engine is read again. So
/// such an id is not compared. An id that states no value stays a label
/// of its object, where a binding's selector can name its key: it is
/// compared as every label is.
#[cfg(feature = "controller")]
fn moved_models_alone(old: &WorkerFacts, next: &WorkerFacts) -> bool {
    old.alike_but_models(next, |old, next| {
        let held = |(name, id): &(&String, &String)| *name != KV_ENGINE_ID_LABEL || id.is_empty();
        old.iter().filter(held).eq(next.iter().filter(held))
    })
}

/// A replica's worker objects: for every row of the membership store that
/// stands one object in the registry, and none beside.
///
/// One row is held apart: a row that names another gateway, on a host
/// whose watcher told the holder its own. The holder keeps that row's
/// entry, and the registry holds no object of it. Its id
/// ([`Self::object`]) is the one the registry reserved for the row's URL.
///
/// Every writer of a row writes through the holder: a door's write call,
/// a standby's applier, a watcher's, and a restore. Each builds the
/// object of a row that arrived, drops the object of a row that went, and
/// replaces the object of a row whose facts changed under the same id in
/// the registry. A new incarnation of a key gets a new object and id.
///
/// A status change builds no object: an object's status leads its row's.
///
/// A row that leaves ends its object behind the store's write of the
/// leave: the object stands in the registry until then. A row registered
/// again under the same key and incarnation is another life under the
/// same id, and starts at the same revision: its object is built anew.
///
/// A store that took another store's rows whole holds another history: a
/// row may stand there under the id and the revision an object was built
/// from and state other facts. The holder trusts no revision it held
/// alone there. It holds each
/// row against the facts read back off its object, beside the revision.
/// Models another writer of the registry set on the object read back as
/// set: a row that states others is laid again.
/// A row whose facts and revision both stand keeps its object: one built
/// again from them would state the same row, and its replacement would
/// start every read of its worker again. Any other
/// row is laid again and
/// keeps its place: its object is replaced under its id in the registry,
/// which carries the standing object's running state over. An entry's
/// revision never moves under an object that stands.
///
/// A cut laid whole lays the cut's own rows, then reads the status the
/// table holds for each. A write the store refuses reads no row.
///
/// The holder is the registry's one writer: an object any other writer left
/// under a row's URL is replaced by the row's.
///
/// Every writer of a row's facts holds the holder's turn from its decision
/// to the journal's telling: a write call, a standby's applier, a
/// watcher's, and a restore. So a first copy cut in that turn states each
/// row the journal told at the copy's place, and none it did not. Three
/// writes move the journal's place with no turn of the holder, and a copy
/// stays whole beside each. A status tell changes no row's facts, and a
/// copy reads the told statuses with the place in one hold of the store's
/// membership lock. A generation's apply and a term's start change no row.
/// A change handed to the store around the holder
/// ([`MemoryStore::follow`]) takes no turn either: no product code hands
/// one so. A row written so has no object,
/// and no copy holds it, until a cut is laid whole. A standby's applier
/// and a watcher also lay it at the next event that tells the row and
/// that the store takes.
///
/// A row takes the place of its own object alone: an object another row
/// holds under its URL is dropped first.
///
/// # A host's write calls
///
/// [`Self::upsert`], [`Self::patch`], [`Self::remove`], [`Self::connect_row`]
/// and [`Self::drain_row`] are the write side of a host that keeps worker
/// objects, and each names no term. A controller's registration calls write
/// through the entries the five stand on, which are private to the crate
/// and take the call's term. Each
/// call decides over the object that stands and tells `store` what it
/// decided. The object the call leaves stands when it returns, and a
/// removed row's object is gone by then. The three calls that write a row
/// ([`Self::upsert`], [`Self::patch`], [`Self::remove`]) run in the
/// holder's turn, one at a time, and take the store's membership lock
/// inside the turn for the store's own write. One that lays an object in
/// another's place then tells `store` that object's status as a status
/// call does: inside the turn and behind the store's write, it takes the
/// object's lock and the store's lock inside it. The two that write a
/// status ([`Self::connect_row`], [`Self::drain_row`]) take no turn: each
/// runs under its object's mutation lock, the registry's lock of one
/// worker, and takes the store's membership lock inside it. So a status
/// call can run at one time with a row call, or with a status call on
/// another object. No lock of the store is held over a
/// write of the registry. A call whose caller read a row that no longer
/// stands so writes nothing. Every call but [`Self::connect_row`] says so
/// in its answer: the caller reads the row again and decides again. A host
/// numbers each life of a key itself. A call takes the incarnation its
/// caller states, and a key registered again under an incarnation it had
/// stands under its old id at the first revision: a patch or a removal
/// guarded by the earlier life's id and revision lands on it. No call asks
/// whether its replica leads. A host asks that before it calls. A
/// controller's door, whose term can end while a status waits for a lock,
/// writes one through the crate's `connect_row_under` and
/// `drain_row_under`, which ask its word of its term under the object's
/// lock and the store's, and hand the term to the store's journal with the
/// status. A leader's write through these calls is told to
/// its log, and its standbys and watchers are sent it as they are sent a
/// registration call's. A host that does not lead must not write: such a
/// write lands in its own store alone, its leader's next event no longer
/// fits that store, and the leader's snapshot takes the write back.
///
/// # A host's read calls
///
/// [`Self::read_row`], [`Self::read_row_under`] and [`Self::checkpoint`]
/// are what a host with a holder reads of its rows. Each takes the
/// holder's turn: a writer of a row waits for the read, and no decision
/// does. A row read alone carries the status its object states, and a
/// cut's row the status the store holds. Either carries the models its
/// object serves now. Each builds the rows it hands back again from
/// their objects: a copy of their facts a call.
///
/// The turn is taken once at a time, and the thread that holds it does
/// not take it again. So code that the holder runs inside a turn must
/// call nothing of the holder that takes the turn: these reads,
/// [`Self::upsert`], [`Self::patch`] and [`Self::remove`] among them.
/// Such a call never returns: it waits for the turn its own thread holds.
///
/// A host's own code runs there too. The store tells its journal of a
/// row's write inside that write's turn. The journal's last call of a
/// write, [`crate::store::Journal::released`], arrives under no lock of
/// the store, and still inside that turn. The overload switch asks the
/// host's `leads` inside its turn ([`Self::state_overload_switch`]).
///
/// The registry numbers its own objects, so an object's id is not its row's.
/// The holder keeps the two together ([`Self::standing`], [`Self::object`]).
/// An object's entry is written before the registry tells of the object, at
/// a build and at a replacement, so a reader the registry's event woke finds
/// it. A reader on a hot path reads it there once and keeps it.
pub struct Objects<G> {
    registry: Arc<WorkerRegistry<G>>,
    /// What makes an object's engine connection, where the host handed one.
    connector: Option<Arc<dyn EngineConnector>>,
    /// The one credential the host's own discovery stamps on the workers
    /// it finds, where the host handed one
    /// ([`Self::with_found_credential`]).
    found: Option<String>,
    /// The HTTP clients the object of a worker the host's own discovery
    /// found dials with, where the host handed them
    /// ([`Self::with_found_http_clients`]).
    found_clients: Option<Arc<WorkerHttpClientCache>>,
    /// The host's own HTTP clients, which the object of every row that
    /// dials over HTTP takes its client from, where the host handed them
    /// ([`Self::with_http_clients`]).
    http_clients: Option<Arc<WorkerHttpClientCache>>,
    /// The host's own breaker settings, which every object is built with,
    /// where the host handed them ([`Self::with_circuit_breaker`]).
    breaker: Option<CircuitBreakerConfig>,
    /// Whether the object of a host-local row is built with its checks off.
    host_local_unchecked: bool,
    /// The gateway this host is at the controller it follows, as that
    /// controller keys it ([`Self::follow_as`]). Zero while no watcher
    /// told one, which names no gateway of a controller: every row is then
    /// one the host dials. Read where a row is put ([`Self::put_beside`]).
    own_gateway: AtomicU64,
    /// The host's own names for models, an alias to its model, where the
    /// host handed them ([`Self::with_model_aliases`]). A card built from
    /// a row carries the ones that name its model.
    model_aliases: HashMap<String, String>,
    /// The overload thresholds an object built from an engine's row states
    /// for each signal its row names none for, where the host asked for
    /// objects with thresholds ([`Self::with_overload_thresholds`]). An
    /// external row's object states its row's own alone.
    overload_defaults: Option<OverloadThresholds>,
    /// Whether those defaults are stated at all: the overload switch of
    /// the document in force, as the host stated it last
    /// ([`Self::state_overload_switch`]). On until a host says otherwise.
    /// Written under the holder's turn, so every build reads one word.
    defaults_on: AtomicBool,
    /// Whether a list lent states the holder's own number for the runtime
    /// of a row that states none ([`Self::numbering_wires`]): a
    /// controller's holder alone.
    #[cfg(feature = "in-process")]
    numbers_wires: bool,
    /// The holder's turn: one runs at a time. It is held through a write
    /// of the holder's own ([`mod@write`]), a standby's event, a cut laid
    /// whole, a door's read, a first copy and the overload switch.
    ///
    /// The order of the locks, said here once: a door's turn or a document
    /// door's lock, then this one, then a turn of the leases' files, then
    /// an object's mutation lock, then the store's membership lock.
    /// Nothing that holds this one takes a door's turn or a document
    /// door's lock, and no lock of the store is held over a write of the
    /// registry.
    turn: Mutex<()>,
    /// The entries, behind a lock that is a leaf of that order. It is
    /// held for a read or a write of the entries alone: under the turn,
    /// under an object's mutation lock, and under a turn of the leases'
    /// files, where the store asks one entry ([`Self::lists_rank`],
    /// [`Self::count_of`]). Under it nothing is taken. Every write of it
    /// is made under the turn.
    held: RwLock<Held>,
    /// How many writes of the holder stand between the store's word that
    /// takes a row out and the end of that row's object ([`Self::leaving`]).
    /// Stepped under the holder's turn.
    leaving: AtomicU32,
    /// How many members of a generation the holder held no row's object
    /// for when it cut the generation's lists ([`Self::unstated`]).
    #[cfg(feature = "in-process")]
    unstated: AtomicU64,
}

impl<G> fmt::Debug for Objects<G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Objects")
            .field("held", &self.held.read().objects.len())
            .finish_non_exhaustive()
    }
}

impl<G> Objects<G> {
    /// For a host that is no gateway: it holds the socket of no host-local
    /// wire, so the object of a row that one gateway alone reaches is built
    /// with its checks off, whatever the row's policy says. A health loop
    /// over the registry then dials no worker its host cannot reach.
    #[must_use]
    pub fn with_host_local_unchecked(mut self) -> Self {
        self.host_local_unchecked = true;
        self
    }

    /// Build each object from a row with overload thresholds: the row's
    /// own, and `defaults` for each signal the row names none for. A row
    /// whose thresholds change is laid again, so its object states the new
    /// ones.
    ///
    /// A row that states the external runtime takes its own alone, at its
    /// first build and at every later one. A gateway registers an engine's
    /// worker with its default thresholds and an external worker with none,
    /// so its monitor judges an external worker by nothing where its
    /// registration names nothing. A gateway's update of a worker's
    /// properties builds the worker again with the defaults, an external
    /// worker too: this holder does not.
    ///
    /// For a host whose own load monitor judges overload: the worker
    /// crate's monitor writes its verdict on an object by the thresholds
    /// the object states, at each load report of its worker.
    ///
    /// Without it an object built from a row states no threshold, and a
    /// load monitor writes no verdict on it: nothing judges such a worker.
    ///
    /// The crate's two defaults are not read here: `defaults` stands in
    /// their place, and with no signal in `defaults` the monitor does not
    /// judge a row that names none. No document names a threshold. The
    /// monitor judges each object by its own report.
    ///
    /// The host states its document's overload switch beside them
    /// ([`Self::state_overload_switch`]). Switched off, an engine's row
    /// takes its own alone too, as an external row does.
    #[must_use]
    pub fn with_overload_thresholds(mut self, defaults: OverloadThresholds) -> Self {
        self.overload_defaults = Some(defaults);
        self
    }

    /// Build each object's cards with the host's own names for their
    /// models. `aliases` maps an alias to its model, and a card carries
    /// each alias that names its model, as a registration on this host
    /// adds one. The registry then answers a lookup under the alias with
    /// the model's workers. An alias of a model no row names reaches no
    /// card.
    ///
    /// For a host that follows a controller's worker list and names models
    /// itself. The names are that host's configuration: no row states one.
    /// The map is handed once and stands for the holder's life.
    ///
    /// Without it a card built from a row carries no alias.
    #[must_use]
    pub fn with_model_aliases(mut self, aliases: HashMap<String, String>) -> Self {
        self.model_aliases = aliases;
        self
    }

    /// For a controller's holder: a worker of a list lent
    /// ([`Self::lent`]) whose row states no runtime states the controller's
    /// own number of the row's runtime over its transport
    /// ([`wire_number`]), the number the controller tells with the row. So
    /// a controller holds a request to one runtime and transport over rows
    /// whose registering party numbered no runtime, a control call's and a
    /// provider's alike. A row whose registration stated a runtime states
    /// that one, as before.
    ///
    /// Without it a worker states what its row's registration stated and
    /// no more. An engine in a host's own process, and the own engine of a
    /// host that follows a controller's rows, read a row with no runtime
    /// as one that meets no demand for a runtime.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn numbering_wires(mut self) -> Self {
        self.numbers_wires = true;
        self
    }
}

impl<G: Generation> Objects<G> {
    /// A holder that writes `registry` and holds nothing yet. Each write
    /// through it lays its row's object, and a cut laid whole lays the
    /// object of every row of the cut.
    pub fn new(registry: Arc<WorkerRegistry<G>>) -> Self {
        Self {
            registry,
            connector: None,
            found: None,
            found_clients: None,
            http_clients: None,
            breaker: None,
            host_local_unchecked: false,
            own_gateway: AtomicU64::new(GatewayId::LOCAL.0),
            model_aliases: HashMap::new(),
            overload_defaults: None,
            defaults_on: AtomicBool::new(true),
            #[cfg(feature = "in-process")]
            numbers_wires: false,
            turn: Mutex::new(()),
            held: RwLock::new(Held::default()),
            leaving: AtomicU32::new(0),
            #[cfg(feature = "in-process")]
            unstated: AtomicU64::new(0),
        }
    }

    /// Tell the holder which gateway its host is at the controller it
    /// follows: `own`, as that controller keys it. From here on a row that
    /// names another gateway as the one that dials it is put as an entry
    /// alone ([`Self::put_beside`]). The host's registry gets no object of
    /// a worker the host cannot dial, and no list of the host holds one.
    /// A row every gateway reaches, and one that names `own`, is put as
    /// before.
    ///
    /// A watcher tells it ahead of each stream it opens on a link, from
    /// the subject the link's welcome echoes. A holder that was told none
    /// puts an object for every row. That is a gateway with no
    /// controller, a controller's own holder, and a host whose watch
    /// opens on a bare client. An entry stands as it was put until its
    /// row is put again: a host's gateway is one for its process's life.
    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host's watcher tells it")
    )]
    pub(crate) fn follow_as(&self, own: GatewayId) {
        self.own_gateway.store(own.0, Release);
    }

    /// Whether this host dials a row that states `from`. While no watcher
    /// told the holder a gateway, it dials every row. Behind that word it
    /// dials a row every gateway reaches, and one that names the gateway
    /// told.
    fn dials_row(&self, from: Reachability) -> bool {
        match (from, self.own_gateway.load(Acquire)) {
            (Reachability::Any, _) => true,
            (Reachability::Gateway(only), own) => own == GatewayId::LOCAL.0 || own == only.0,
        }
    }

    /// Whether a write of the holder stands between the store's word that
    /// took a row out and the end of that row's object. Such a write is a
    /// removal, a key's next life, or a cut laid whole. Inside it the
    /// row's worker is no member of the store, and a list lent still holds
    /// it as its object states it.
    ///
    /// The holder counts such a write ahead of the store's write. It
    /// counts it out behind the object's end, and where the store refused
    /// the write. A write whose second step did not return stays counted:
    /// the answer is yes from then on.
    ///
    /// A yes read behind a load of the store's world says nothing of that
    /// world. A no read there says, of every row a write of the holder
    /// had taken out of that world, that its object's end has returned:
    /// the count is let go behind that end, and this read takes it with
    /// it.
    ///
    /// A host that places its controller's answer asks it too. Inside the
    /// write of a key's next life the registry lists the old life's object
    /// under the next life's entry, and a target is not placed on that one.
    #[cfg_attr(
        not(any(test, feature = "controller", feature = "follower")),
        expect(
            dead_code,
            reason = "a controller's deciding thread and a follower's placing ask it"
        )
    )]
    pub(crate) fn leaving(&self) -> bool {
        self.leaving.load(Acquire) != 0
    }

    /// Hand every object built from here on `connector`, which makes its
    /// engine connection. No row holds one: it is the host's. Without it an
    /// object of a gRPC or a host-local worker refuses its connect, which
    /// suits a host that reads no engine.
    #[must_use]
    pub fn with_connector(mut self, connector: Arc<dyn EngineConnector>) -> Self {
        self.connector = Some(connector);
        self
    }

    /// Hand the object of each row the host's own discovery made
    /// ([`DISCOVERY`]) `credential`, when it is built: the one key such a
    /// host calls every worker it finds with. It is the host's own, read
    /// at its start, and no row, log or watch holds it. So a replica that
    /// did not register a found row builds that row's object with the key
    /// all the same, where it was started with the same one: a standby
    /// that applies its leader's rows, and the replica that takes the
    /// lead behind it.
    ///
    /// A row of any other maker takes none of it. An object takes it at
    /// its build: one that stands keeps what it was built with.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "the stock controller's holder hands it")
    )]
    #[must_use]
    pub(crate) fn with_found_credential(mut self, credential: String) -> Self {
        self.found = Some(credential);
        self
    }

    /// Hand the object of each row the host's own discovery made
    /// ([`DISCOVERY`]) its HTTP client from `clients`, when it is built:
    /// one that presents the host's client identity and trusts its private
    /// CAs. They are the host's own, read at its start, as its found
    /// credential is ([`Self::with_found_credential`]). So a replica that
    /// did not register a found row dials that row's worker with them all
    /// the same, where it was started with the same files.
    ///
    /// A row of any other maker takes none of them. It takes the host's
    /// own where the host handed those too ([`Self::with_http_clients`]),
    /// as the stock controller does, and keeps the worker crate's own
    /// client else. An object takes its client at its build: one that
    /// stands keeps it.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "the stock controller's holder hands them")
    )]
    #[must_use]
    pub(crate) fn with_found_http_clients(mut self, clients: Arc<WorkerHttpClientCache>) -> Self {
        self.found_clients = Some(clients);
        self
    }

    /// Hand the object of each row that dials over HTTP its client from
    /// `clients`, the host's own cache, when it is built: so a worker of
    /// another's list is dialed with the host's request timeout, its pooled
    /// connection's idle timeout and its private CAs, as a worker the host
    /// registers is. A row states no pool of its own: its client is the
    /// cache's for the default pool. On a clear-text URL that client speaks
    /// HTTP/2 by prior knowledge where the row states that its worker
    /// answered it ([`WorkerFacts::http_version`]) and the cache is built
    /// for HTTP/2 upstreams, and HTTP/1.1 else.
    ///
    /// The cache carries what the host built it with. Where that holds a
    /// client certificate, every such worker is presented it: a host that
    /// follows a list it did not write builds this cache with none.
    ///
    /// A gRPC row and a row of the host-local wire keep the worker crate's
    /// own client, unbuilt. A row the host's own discovery made keeps its
    /// found client where the host handed found clients too: the stock
    /// controller hands both where its start gave a client identity or a
    /// CA. An object takes its client at its build: one that stands keeps
    /// it. Where the cache builds no client, one warning a process says
    /// so, and each object keeps the worker crate's own.
    #[must_use]
    pub fn with_http_clients(mut self, clients: Arc<WorkerHttpClientCache>) -> Self {
        self.http_clients = Some(clients);
        self
    }

    /// The HTTP clients that a registration of the stock controller probes
    /// a worker with, so a registration's probe and its row's object hold
    /// one client. Under `found` they are the host's found clients
    /// ([`Self::with_found_http_clients`]): the controller's start gave an
    /// identity or a CA. Else they are the host's own
    /// ([`Self::with_http_clients`]). Where the host handed none of that
    /// kind, they are the clients that the asker's `own` builds.
    #[cfg(feature = "discovery")]
    pub(crate) fn registration_clients(
        &self,
        found: bool,
        own: impl FnOnce() -> WorkerHttpClientCache,
    ) -> Arc<WorkerHttpClientCache> {
        let handed = if found {
            &self.found_clients
        } else {
            &self.http_clients
        };
        handed.as_ref().map_or_else(|| Arc::new(own()), Arc::clone)
    }

    /// The connector that a registration of the stock controller reads a
    /// worker through: the one the host handed for its objects' engine
    /// connections ([`Self::with_connector`]), so a registration's reads of
    /// a worker and that worker's object dial through one connector. Where
    /// the host handed none, it is the engine clients' own.
    #[cfg(feature = "discovery")]
    pub(crate) fn registration_connector(&self) -> Arc<dyn EngineConnector> {
        match &self.connector {
            Some(handed) => Arc::clone(handed),
            None => Arc::new(smg_grpc_client::engine_port::GrpcConnector),
        }
    }

    /// Build each object with `settings`, the host's own breaker settings:
    /// so a worker of another's list is held back, and tried again, where
    /// a worker the host registers is. A row states no breaker settings of
    /// its own, so every object takes these.
    ///
    /// A host that hands none builds its objects on the worker crate's
    /// default: five failures in a row open a breaker for 30 seconds, each
    /// within 60 seconds of the one before, and two successes in a row
    /// close it. The stock controller hands none.
    ///
    /// An object takes the settings at its build. One laid in a standing
    /// object's place is built with the same settings, so it keeps that
    /// object's breaker: its count of failures and its open window.
    #[must_use]
    pub fn with_circuit_breaker(mut self, settings: CircuitBreakerConfig) -> Self {
        self.breaker = Some(settings);
        self
    }

    /// Hand the holder the KV tables its rows' lanes are made in. The
    /// holder states each row to them where it states the row's facts, and
    /// retires the row's lane where the row leaves: a lane stands exactly
    /// while a rank's batch can be routed to its row. The host's cache-event
    /// feed reads the tables here ([`Self::kv_tables`]), so they are stated
    /// once. A holder handed none makes no lane, which suits a host that
    /// indexes no cache event.
    #[must_use]
    pub fn with_kv_tables(mut self, tables: Arc<KvTables>) -> Self {
        self.held.get_mut().tables = Some(tables);
        self
    }

    /// The KV tables the host handed the holder ([`Self::with_kv_tables`]),
    /// where it handed any.
    pub fn kv_tables(&self) -> Option<Arc<KvTables>> {
        self.held.read().tables.clone()
    }

    /// Hand the holder the host's trees of the prompts it sent. The holder
    /// tells them each row whose object ends, by that object's address, so
    /// a tree names no removed worker past its next pass. A row whose next
    /// life takes its object's place in every list it stood in is told to
    /// nobody: the trees keep what its address was sent. One whose next
    /// life left a list is told as an end is. A holder handed none tells
    /// nobody, which suits a host that lends its engine no tree.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn with_sent_trees(mut self, trees: Arc<SentTrees>) -> Self {
        self.held.get_mut().sent = Some(trees);
        self
    }

    /// The trees the host handed the holder ([`Self::with_sent_trees`]),
    /// where it handed any.
    #[cfg(feature = "controller")]
    pub(crate) fn sent_trees(&self) -> Option<Arc<SentTrees>> {
        self.held.read().sent.clone()
    }

    /// State the overload switch of the host's document in force: whether
    /// the defaults of [`Self::with_overload_thresholds`] are stated at
    /// all. Off, the object of an engine's row states its row's own
    /// thresholds alone, as an external row's does, and the monitor judges
    /// no worker that names none. A holder that was handed no defaults
    /// keeps the word and builds as before.
    ///
    /// Where the word moved, lay again the object of each row it changes:
    /// an engine's row that names none for a signal the defaults state.
    /// Each is built anew from the row as the holder holds it, read back
    /// from its standing object, and takes that object's place, under its
    /// id and with its running state. A row that names both of its own,
    /// and an external row, keep their objects. The same word again lays
    /// nothing.
    /// The call holds the holder's turn from the word to the last lay, so
    /// every build reads one word. It reads no row of `store`: a row the
    /// holder has not read yet, and another life of a row under its id,
    /// are built under the word where a cut laid whole lays them. So a host
    /// that states the word ahead of its first write builds each object
    /// once.
    ///
    /// A host calls it where its document takes force. A controller's
    /// document door does, behind each generation's entry and inside the
    /// door's lock, which comes ahead of the holder's turn.
    ///
    /// An object laid again loses its overload verdict until its worker's
    /// next load report, the verdict of its row's own threshold too: the
    /// registry's replacement releases it.
    /// One laid with no threshold, which no report judges, keeps none that
    /// a report set inside that replacement: the holder releases it again
    /// behind the registry's swap.
    ///
    /// An object laid again took its standing object's status. Behind each
    /// lay the call settles that status with the table's, as a write call
    /// does behind a put that replaces ([`Self::upsert`]): a move a health
    /// driver made on the standing object ahead of its telling finds that
    /// object replaced, and tells nothing. `leads` is the host's own word
    /// of its lead, asked inside the holder's turn, under the object's
    /// lock and again under the store's. It must call nothing that takes
    /// the turn, that object's lock or the store's lock: none of the
    /// holder's read, write or status calls. Where it holds, the table is
    /// told the object's status.
    /// Where it does not, the table is not written, and the object takes
    /// the status its row holds.
    ///
    /// An object laid again shares its standing object's KV transfer
    /// engine state: the id in force, and a re-read of it that is still
    /// owed or that ends behind the lay. An id no row states yet stays
    /// to tell: the tell behind the next probe that passes writes the
    /// row.
    /// Return how many objects were laid again.
    pub fn state_overload_switch(
        &self,
        store: &MemoryStore,
        on: bool,
        leads: &dyn Fn() -> bool,
    ) -> usize {
        let _turn = self.turn.lock();
        if self.defaults_on.swap(on, Relaxed) == on {
            return 0;
        }
        let Some(defaults) = self.overload_defaults else {
            return 0;
        };
        let changed: Vec<WorkerId> = {
            let held = self.held.read();
            let rows = held.rows.values().map(|laid| &laid.remainder);
            rows.filter(|row| takes_default(row.overload, &row.engine_kind, defaults))
                .map(|row| row.standing.row)
                .collect()
        };
        let mut laid = 0;
        // Each row as the holder holds it: a row the holder has not read
        // is built under the word where a cut laid whole lays it.
        for object in changed.into_iter().filter_map(|id| self.object(id)) {
            let (Some(row), Some(stood)) = (self.row_of(&object), self.remainder(&object)) else {
                continue;
            };
            // The object is built again of what its worker is now. This
            // lay writes no row, so the entry keeps the models its row
            // stated: a write over the row hands the store those
            // ([`Self::row_before`]), whatever a refresh of the worker's
            // cards set on the object since.
            let beside = RowRemainder {
                models: stood.models.clone(),
                ..RowRemainder::of(&row)
            };
            self.put_beside(&row, self.build_again(&row), beside, OldLife::Ends);
            // What lays an object in another's place settles the two.
            self.settle_row(store, row.id, row.revision, leads);
            laid += 1;
        }
        laid
    }

    /// The registry the objects stand in.
    pub fn registry(&self) -> &Arc<WorkerRegistry<G>> {
        &self.registry
    }

    /// Whether this host dials `worker`. No for the object of a row that
    /// one gateway alone reaches, where the host asked for such an object
    /// with its checks off ([`Self::with_host_local_unchecked`]). Yes for
    /// every other, for a worker the holder laid no object for, and for
    /// every worker of a host that asked for no such object. What a
    /// host's load monitor asks its workers by
    /// ([`load_monitor`](super::load_monitor)).
    ///
    /// The answer is the row's reach as the object's entry holds it. A
    /// row that states another reach is laid again and its object built
    /// anew, so the answer stands for an object's life.
    pub(super) fn dials(&self, worker: &dyn Worker) -> bool {
        if !self.host_local_unchecked {
            return true;
        }
        let Some(object) = self.registry.get_id_by_url(worker.url()) else {
            return true;
        };
        let held = self.held.read();
        held.rows
            .get(&object)
            .is_none_or(|laid| laid.remainder.reachable_from == Reachability::Any)
    }

    /// The row the object under `object` stands for, with the revision it
    /// was built from; `None` for an id the holder laid no object under, or
    /// one whose object ended. The id reserved for a row its host does not
    /// dial answers that row.
    pub fn standing(&self, object: &ObjectId) -> Option<RowRevision> {
        let held = self.held.read();
        held.rows.get(object).map(|laid| laid.remainder.standing)
    }

    /// What the row of the object under `object` states and the object
    /// does not hold as stated: the facts a decision reads of the row
    /// alone among them. `None` as [`Self::standing`] answers it. The
    /// remainder is shared with the entry: a row laid again gets another.
    pub(crate) fn remainder(&self, object: &ObjectId) -> Option<Arc<RowRemainder>> {
        let held = self.held.read();
        held.rows
            .get(object)
            .map(|laid| Arc::clone(&laid.remainder))
    }

    /// The row the object under `object` stands for, read back from the
    /// object and what the holder keeps beside it, the two as one turn
    /// of the entry holds them. It is the row the object was laid from,
    /// with the object's own status: no table of rows is read. `None`
    /// as [`Self::standing`] answers it.
    pub(crate) fn row_of(&self, object: &ObjectId) -> Option<WorkerRow> {
        let held = self.held.read();
        held.rows
            .get(object)
            .map(|laid| laid.remainder.row(laid.object.as_ref()))
    }

    /// The row before a write over the row the object under `object`
    /// stands for, as the holder hands it to the store: the row of
    /// [`Self::row_of`] with the models that row stated
    /// ([`RowRemainder::row_before`]). A read of a row takes
    /// [`Self::row_of`]. A write over one decides over that read too, and
    /// hands the store this one. `None` as [`Self::row_of`] answers it.
    fn row_before_of(&self, object: &ObjectId) -> Option<WorkerRow> {
        let held = self.held.read();
        held.rows
            .get(object)
            .map(|laid| laid.remainder.row_before(laid.object.as_ref()))
    }

    /// The row and revision the holder built this object from. A writer
    /// holding the object's registry lock uses this to name that revision.
    pub fn standing_of(&self, id: &ObjectId, object: &Arc<dyn Worker>) -> Option<RowRevision> {
        self.held
            .read()
            .rows
            .get(id)
            .filter(|laid| Arc::ptr_eq(&laid.object, object))
            .map(|laid| laid.remainder.standing)
    }

    /// What the worker `list` lends under the row id `id` says of its row
    /// ([`RowLent`]): what a pair's lease keeps of its prefill's row, read
    /// of the object a decision's own generation lends. `place` is where
    /// the caller holds that worker to stand in the list. The list's facts
    /// are asked the id at that place, and walked only where the place
    /// states none or another worker's. Then comes one read of the entry
    /// under its read lock.
    #[cfg(feature = "controller")]
    pub(crate) fn row_lent(&self, list: LentList<'_>, id: WorkerId, place: Option<u32>) -> RowLent {
        let facts = list.facts.unwrap_or_default();
        let lent = |fact: &FixedFacts| fact.id == Some(id);
        let stated = place.map(|place| place as usize);
        let stated = stated.filter(|&place| facts.get(place).is_some_and(lent));
        let place = stated.or_else(|| facts.iter().position(lent));
        let Some(worker) = place.and_then(|place| list.workers.get(place)) else {
            return RowLent::Absent;
        };
        let held = self.held.read();
        match held.objects.get(&id) {
            Some((_, laid)) if Arc::ptr_eq(&laid.object, worker) => {
                RowLent::At(laid.remainder.standing.revision)
            }
            _ => RowLent::Moved,
        }
    }

    /// The row the holder holds this very `object` for, found by the
    /// object itself: one read of the entry under its read lock, one lookup
    /// of a word. `None` for an object the holder laid no entry for, and
    /// for one another object was laid in the place of: a key's next life
    /// stands under the same URL with a row of its own, and an object of
    /// the old life finds none here. What a host that placed a request on
    /// the object reads its controller's row of the worker by.
    ///
    /// The answer is the holder's alone, where [`Self::standing_of`] is
    /// asked behind a read of the registry. Inside the two steps of a
    /// write the two differ: an object the registry has let go answers its
    /// row here until the holder's own entry leaves.
    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host under a controller reads it")
    )]
    pub(crate) fn row_standing(&self, object: &Arc<dyn Worker>) -> Option<WorkerId> {
        self.held.read().by_object.get(&place_of(object)).copied()
    }

    /// The reach the row `row` states, as the row's entry holds it: the
    /// wires its worker states, and who dials it. `None` for a row the
    /// holder keeps no entry of. An entry that stands alone answers its
    /// row's reach too: no list holds its worker. A host under a
    /// controller reads by it what its controller takes of a worker for
    /// that host.
    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host under a controller reads it")
    )]
    pub(crate) fn reach_of(&self, row: WorkerId) -> Option<Reach> {
        let held = self.held.read();
        held.objects
            .get(&row)
            .map(|(_, laid)| Reach::of(&laid.remainder))
    }

    /// [`Self::row_standing`] with the reach that row states
    /// ([`Self::reach_of`]): the two in one turn of the entry's read lock,
    /// so they are of one lay.
    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host under a controller reads it")
    )]
    pub(crate) fn reach_standing(&self, object: &Arc<dyn Worker>) -> Option<(WorkerId, Reach)> {
        let held = self.held.read();
        let row = *held.by_object.get(&place_of(object))?;
        let (_, laid) = held.objects.get(&row)?;
        Some((row, Reach::of(&laid.remainder)))
    }

    /// The number this host's controller reads the workers of `list` by
    /// that a request is held to: the workers the host states the runtime
    /// `held` of ([`FixedFacts::demands`]), a number of the host's own. A
    /// controller reads a row by the runtime its registration stated, and
    /// by the number it told of the row's runtime over its transport where
    /// the registration stated none
    /// ([`WorkerFacts::wire_number`]).
    ///
    /// - [`HeldRows::AsStated`] where the list carries no facts: the host
    ///   states nothing of its workers, and its frame states the demand as
    ///   the request does.
    /// - [`HeldRows::Number`] where the rows of all those workers are read
    ///   by one number, and that number names no other worker of the list.
    /// - [`HeldRows::NoNumber`] where the list carries facts and none of
    ///   its workers states `held`: an answer names a worker of the list,
    ///   and the host holds the request to none of them. So too where one
    ///   of the held workers stands for no row here, the row of one states
    ///   no runtime and was told no number, or two are read by two
    ///   numbers. A controller would hold such a request to some of the
    ///   workers its host holds it to, or to none. So too where a
    ///   registration stated the number and a worker of the list that the
    ///   request is not held to is read by it: the controller could answer
    ///   that worker, and its host would pass the answer over.
    ///
    /// A told number names the held workers alone, with nothing more
    /// read: a controller makes it of the row's runtime and transport, and
    /// the host holds the request to the workers of one runtime and
    /// transport. A number a registration stated is its party's own and
    /// holds no such word, so the list's other workers are read for it
    /// there, and there alone.
    ///
    /// One read of the holder's entries, under their read lock: two
    /// lookups of a word for each worker the request is held to, and none
    /// for any other where the number was told.
    #[cfg(feature = "follower")]
    pub(crate) fn read_by(&self, list: LentList<'_>, held: u32) -> HeldRows {
        let Some(facts) = list.facts else {
            return HeldRows::AsStated;
        };
        let entries = self.held.read();
        // The number a controller reads a worker's row by, and whether the
        // row's registration stated it; `None` for a worker with no row.
        let read_of = |worker: &Arc<dyn Worker>| {
            let row = entries.by_object.get(&place_of(worker));
            let (_, laid) = row.and_then(|row| entries.objects.get(row))?;
            Some(match laid.remainder.demand_facts.runtime {
                0 => (laid.remainder.wire_number, false),
                stated => (stated, true),
            })
        };
        let stated = || list.workers.iter().zip(facts);
        let mut read = None;
        let mut registered = false;
        for (worker, _) in stated().filter(|(_, facts)| facts.demands.runtime == held) {
            let Some((number, by_registration)) = read_of(worker) else {
                return HeldRows::NoNumber;
            };
            if number == 0 || read.is_some_and(|read| read != number) {
                return HeldRows::NoNumber;
            }
            read = Some(number);
            registered |= by_registration;
        }
        // Nobody of the list is held: an answer could name no worker the
        // host would send the request to.
        let Some(number) = read else {
            return HeldRows::NoNumber;
        };
        let mut others = stated().filter(|(_, facts)| facts.demands.runtime != held);
        let named = |(worker, _)| read_of(worker).is_some_and(|(other, _)| other == number);
        if registered && others.any(named) {
            return HeldRows::NoNumber;
        }
        HeldRows::Number(number)
    }

    /// The registry's id of the object that stands for `row`. For a row
    /// its host does not dial it is the id the registry reserved for the
    /// row's URL: no object stands under it.
    pub fn object(&self, row: WorkerId) -> Option<ObjectId> {
        let held = self.held.read();
        held.objects.get(&row).map(|(id, _)| id.clone())
    }

    /// The row of rank `rank` of the engine whose rank 0 row is `row`:
    /// `row` itself for rank 0, else the row that dials the same address
    /// under that rank. `None` where the holder laid no such row, holds no
    /// object for `row`, or `row` stands above rank 0 by the facts it is
    /// laid from. Only an engine's rank 0 row holds the engine's one events
    /// stream, and the stream's writer routes a rank's batch by this
    /// answer: a row laid again above rank 0 routes none. The row's
    /// entry is found by one lookup, by the row's id; a rank above 0
    /// reads the engine's ranks too, by the address the row's object
    /// dials.
    pub fn rank_row(&self, row: WorkerId, rank: u16) -> Option<WorkerId> {
        let held = self.held.read();
        let (_, laid) = held.objects.get(&row)?;
        if laid.remainder.dp_rank != 0 {
            return None;
        }
        if rank == 0 {
            return Some(row);
        }
        held.ranks
            .get(engine_of(laid.object.as_ref()))?
            .iter()
            .find(|&&(ranked, _)| ranked == rank)
            .map(|&(_, row)| row)
    }

    /// The rows of every rank of the engine whose rank 0 row is `row`,
    /// its own among them: the rows that dial the address `row`'s object
    /// dials. None where the holder holds no object for `row`, or `row`
    /// stands above rank 0 by the facts it is laid from: such a row's
    /// stream is routed no rank ([`Self::rank_row`]). One read of the
    /// entry under its read lock.
    pub(crate) fn rank_rows(&self, row: WorkerId) -> Vec<WorkerId> {
        let held = self.held.read();
        let lowest = held.objects.get(&row);
        let lowest = lowest.filter(|(_, laid)| laid.remainder.dp_rank == 0);
        let ranks = lowest.and_then(|(_, laid)| held.ranks.get(engine_of(laid.object.as_ref())));
        let ranks = ranks.into_iter().flatten();
        ranks.map(|&(_, ranked)| ranked).collect()
    }

    /// Whether the row `row` stands at rank `rank`, by the facts its
    /// object was laid from. `false` for a row the holder holds no object
    /// for. Asked of the worker a dispatch report names, which may have
    /// left or changed its rank since its decision. One read of the
    /// entry under its read lock, one lookup by the row's id, a leaf: the
    /// caller may hold a turn of the leases' files.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's word to its engine asks it")
    )]
    pub(crate) fn lists_rank(&self, row: WorkerId, rank: u16) -> bool {
        let held = self.held.read();
        held.objects
            .get(&row)
            .is_some_and(|(_, laid)| laid.remainder.dp_rank == rank)
    }

    /// The object that stands for the row `row`, owned; `None` for a row
    /// the holder holds no object for. Asked of the worker a request's end
    /// names, which may have left since its decision, of the worker a
    /// controller's answer names, and by a lay in the standing object's
    /// place. One read of the
    /// entry under its read lock, one lookup by the row's id, a leaf: the
    /// caller may hold a turn of the leases' files. The lock is let go
    /// before the answer returns, so nothing is asked of the object under
    /// it.
    pub(crate) fn object_of(&self, row: WorkerId) -> Option<Arc<dyn Worker>> {
        let held = self.held.read();
        held.objects
            .get(&row)
            .map(|(_, laid)| Arc::clone(&laid.object))
    }

    /// How many objects stand.
    pub fn len(&self) -> usize {
        self.held.read().objects.len()
    }

    /// Whether no object stands.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows a cut of `rows` drops, by the objects that stand: the id
    /// of each row that holds an object and that the cut does not name.
    /// It is the one list of a cut's dropped rows. The store's entry is
    /// handed their rows by it, and [`Self::reconcile`] ends their objects
    /// by it.
    fn dropped_by(&self, rows: &[WorkerRow]) -> Vec<WorkerId> {
        let stand: HashSet<WorkerId> = rows.iter().map(|row| row.id).collect();
        let held = self.held.read();
        let gone = held.objects.keys().filter(|id| !stand.contains(id));
        gone.copied().collect()
    }

    /// A cut's rows, whole: the objects of rows that went (`gone`, by
    /// [`Self::dropped_by`]) whose URL no row of the cut takes are dropped
    /// first, then every row its object does not state as it stands is
    /// laid again. No
    /// revision held is trusted alone here: in another history, a row
    /// under a held id and revision may be another life with other
    /// facts. The facts are compared beside it, read back off the object. A row that
    /// stands so may still be another life, made by another or admitted at
    /// another time: its object stays, and its entry is stated again.
    ///
    /// A row that went whose URL a row of the cut takes is not dropped
    /// first. It leaves at that row's put, behind the build of the object
    /// laid in its place ([`Self::put_beside`]). So a cut that names every
    /// address under another id leaves a model of two workers or more one
    /// of them at every write of the registry. One that no put ended is
    /// dropped behind the lays: no object outlives the cut that dropped
    /// its row.
    ///
    /// `old` says what that put does with the row that went
    /// ([`OldLife`]). Under a watcher's snapshot its object stays until the
    /// registry's write lays the new row's in its place, with its running
    /// state: a request in flight at the address still counts on the
    /// object that stands, and the registry removes nothing. A row this
    /// host does not dial stands alone as before, and the object leaves.
    fn reconcile(&self, rows: &[WorkerRow], gone: Vec<WorkerId>, old: OldLife) {
        let taken: HashSet<&str> = if gone.is_empty() {
            HashSet::new()
        } else {
            rows.iter().map(|row| row.facts.key.as_str()).collect()
        };
        let replaced = |id: &WorkerId| {
            let object = self.object_of(*id);
            object.is_some_and(|object| taken.contains(object.url()))
        };
        let (replaced, gone): (Vec<_>, Vec<_>) = gone.into_iter().partition(replaced);
        for id in gone {
            self.end(id);
        }
        for row in rows {
            if self.stands(row) {
                if self.remade(row) {
                    self.restate(row);
                }
            } else {
                self.lay(row, old);
            }
        }
        for id in replaced {
            self.end(id);
        }
    }

    /// Whether `row`'s object states the row as it stands now: the
    /// revision it stands at, and the facts the row states, read back off
    /// the object. One that does keeps its object and its place. Models
    /// set on the object since its build read back as set: a row that
    /// states others does not stand.
    fn stands(&self, row: &WorkerRow) -> bool {
        let held = self.held.read();
        held.objects.get(&row.id).is_some_and(|(_, laid)| {
            laid.remainder.standing.revision == row.revision
                && laid.remainder.row(laid.object.as_ref()).facts == row.facts
        })
    }

    /// Whether the entry kept for `row` names another maker of the row,
    /// another time it was admitted at, or other models as stated, than
    /// the row states. Models set on the object since its build can read
    /// back as the row's while the entry keeps the ones its own row
    /// stated.
    fn remade(&self, row: &WorkerRow) -> bool {
        let held = self.held.read();
        held.objects.get(&row.id).is_some_and(|(_, laid)| {
            laid.remainder.maker != row.maker
                || laid.remainder.admitted_at != row.admitted_at
                || *laid.remainder.models != *row.facts.models
        })
    }

    /// The status the table holds for the row an object was built from,
    /// where the row stands at that revision still: what an object takes
    /// from the table. It is the store's read of one told status
    /// ([`MemoryStore::told_status`]): no row is copied. Read under the
    /// object's mutation lock, so of two such reads the later one's
    /// status stands on the object.
    fn table_status(store: &MemoryStore, standing: RowRevision) -> Option<ObjectStatus> {
        store
            .told_status(standing.row, standing.revision)
            .map(status)
    }

    /// Read the row's told status under the lock the health adapter
    /// writes under. The object's entry must still name that row and its
    /// current revision. The registry writes the status it is handed and
    /// tells it. The status is dated as one a move brought
    /// ([`Since::follow`]).
    fn copy_status(&self, store: &MemoryStore, row: WorkerId) {
        self.copy_status_dated(store, row, Since::follow);
    }

    /// [`Self::copy_status`], with how the status is dated behind the
    /// write: [`Since::follow`] for one told status, [`Since::anew`] for a
    /// row of a cut laid whole.
    #[inline(never)]
    fn copy_status_dated(&self, store: &MemoryStore, row: WorkerId, dating: Dating) {
        let Some(id) = self.object(row) else {
            return;
        };
        let Some(object) = self.registry.get(&id) else {
            self.copy_status_alone(store, row, &id);
            return;
        };
        let write = |object: &Arc<dyn Worker>| {
            let next = self
                .standing_of(&id, object)
                .and_then(|standing| Self::table_status(store, standing));
            // The registry writes it, as it writes the adapter's: one
            // status event to its subscribers, and what goes with a
            // promotion. A status that stands writes nothing.
            ((), next)
        };
        let revision = object.revision();
        // A status the copy moved stands from here: the word is dated
        // behind the registry's write.
        if self
            .registry
            .apply_if_revision(&id, revision, write)
            .is_some()
        {
            self.date_status(&id, revision, dating);
        }
    }

    /// [`Self::copy_status`] for an entry that stands alone
    /// ([`Self::put_alone`]): the registry holds no object under `id`, so
    /// no write of it takes the told status. The entry's object is the
    /// row's record, and a status written on that object would publish
    /// its worker's series. So the entry takes an object built again from
    /// its row in the status the table holds, where that is another than
    /// its own. Nothing is registered, and nothing is told.
    fn copy_status_alone(&self, store: &MemoryStore, row: WorkerId, id: &ObjectId) {
        let standing = { self.held.read().rows.get(id).cloned() };
        let Some(standing) = standing else {
            return;
        };
        let at = standing.remainder.standing;
        let Some(told) = store.told_status(at.row, at.revision) else {
            return;
        };
        if status(told) == standing.object.status() {
            return;
        }
        let mut read = standing.remainder.row(standing.object.as_ref());
        read.status = told;
        let object = self.build_again(&read);
        let laid = Laid {
            count: host_count::of(&object),
            since: Arc::new(Since::new(object.status(), Instant::now())),
            object,
            ..standing
        };
        self.held.write().replace(row, Some((id.clone(), laid)));
    }

    /// Date the status of the object under `id`, behind a status write of
    /// the holder: under the object's mutation lock, with the status it
    /// holds there. The instant is read behind the move: a word is never
    /// dated ahead of the status it names. The registry is told no status
    /// here and tells no event.
    ///
    /// `dating` is [`Since::follow`] behind every write but a cut's.
    /// Where the object's word names the status already nothing moved,
    /// and the time that stood stands on. So a write that left the status
    /// as it stood dates nothing, and neither does a move that was taken
    /// back. Behind a cut laid whole it is [`Since::anew`]: the status
    /// stands from the lay.
    ///
    /// Every status the holder writes or tells passes
    /// [`Self::status_under`] or [`Self::copy_status`], and each dates the
    /// word here. A status another writer moves is dated at the holder's
    /// next write of that object: until then the word names another
    /// status, and a reader is told no time.
    fn date_status(&self, id: &ObjectId, revision: u64, dating: Dating) {
        let since = {
            let held = self.held.read();
            held.rows.get(id).map(|laid| Arc::clone(&laid.since))
        };
        let Some(since) = since else {
            return;
        };
        let date = |object: &Arc<dyn Worker>| {
            dating(&since, object.status(), Instant::now());
            ((), None)
        };
        self.registry.apply_if_revision(id, revision, date);
    }

    /// Drop the object held for the row `id`, where one is. An entry that
    /// stands alone ([`Self::put_beside`]) leaves with the id the registry
    /// reserved for its URL: no worker ever stood under it.
    ///
    /// Only a reservation that names the entry's own id is released.
    /// Where another writer took the entry's object out, the registry
    /// forgot the id of its URL with it. The id the URL names then is one
    /// a put reserved ahead of this end, and that put's object goes under
    /// it.
    fn end(&self, id: WorkerId) {
        let Some(held) = self.object(id) else {
            return;
        };
        // The registry first: the entry stands while its event is sent.
        if self.registry.remove(&held).is_none() {
            // The URL is copied out: nothing is taken under the entries' lock.
            let url = {
                let entries = self.held.read();
                let laid = entries.rows.get(&held);
                laid.map(|laid| laid.object.url().to_owned())
            };
            let own = |url: &String| {
                let reserved = self.registry.get_id_by_url_or_reservation(url);
                reserved.as_ref() == Some(&held)
            };
            if let Some(url) = url.filter(own) {
                self.registry.release_reservation(&url);
            }
        }
        self.held.write().end(id);
    }

    /// Lay `row`'s object: one built from the row. `old` is the put's
    /// word on an object another row holds under the URL.
    ///
    /// A watcher's snapshot hands on at every row it lays
    /// ([`OldLife::HandsOn`]). So each such row that reads pending as built
    /// is admitted anew ([`Self::put`]): another worker's next life, and
    /// a row laid again under its own id, whose revision or facts moved.
    /// A cut trusts no held id ([`Self::reconcile`]). Either reads pending
    /// in its replacement where the holder laid the object that stood: a
    /// drain's mark on that object is cleared there
    /// ([`Self::put_beside`]). A told change in place keeps its counts,
    /// and a restore's lay ends the standing object first.
    fn lay(&self, row: &WorkerRow, old: OldLife) {
        self.put(row, self.build(row), old);
    }

    /// State the entry of the object that stands for `row` again, from the
    /// row: its maker and the time it was admitted at. The caller found the
    /// row's facts and revision to be the ones its object states
    /// ([`Self::stands`]), so nothing a generation's lists, pair classes or
    /// encode columns are derived from moves here, and the registry is not
    /// written. The object stays, and its count with it. An entry that
    /// stands alone states no rank and takes no lane here either
    /// ([`Self::put_alone`]).
    fn restate(&self, row: &WorkerRow) {
        let dialed = self.dials_row(row.facts.reachable_from);
        let held = &mut *self.held.write();
        let standing = held.objects.get(&row.id);
        let Some((id, standing)) = standing.map(|(id, laid)| (id.clone(), laid.clone())) else {
            return;
        };
        let remainder = Arc::new(RowRemainder::of(row));
        let laid = Laid {
            remainder,
            ..standing
        };
        held.replace(row.id, Some((id, laid)));
        if dialed {
            held.state(row);
        }
    }

    /// Build the object of `row` for a lay that writes no row, where
    /// `row` was read back off the object the holder holds for it. The
    /// object is built of the labels its standing object was built of,
    /// and shares that object's KV transfer engine state, as a worker's
    /// metadata update shares it
    /// ([`BasicWorker::share_kv_engine_state`]).
    ///
    /// The row read back states the id in force among its labels. An
    /// object built of those labels would hold an id a health loop read
    /// again as the one it was built with: the tell behind the next
    /// probe that passes would find nothing to write
    /// ([`Self::tell_engine_id`]), and the table, the journal and every
    /// follower would keep the old id. Built of its standing object's
    /// labels, it leaves the tell owed.
    ///
    /// The shared state is the id in force and the mark of a re-read
    /// that did not complete. So a re-read still owed is made at the
    /// next probe, and an id a probe of the standing object reads behind
    /// the lay reaches the object laid in its place.
    fn build_again(&self, row: &WorkerRow) -> Arc<dyn Worker> {
        let standing = self.object_of(row.id);
        let standing = standing
            .as_deref()
            .and_then(|object| object.as_any().downcast_ref::<BasicWorker>());
        let Some(standing) = standing else {
            return self.build(row);
        };
        let mut object = self.built(&as_built(row, standing));
        object.share_kv_engine_state(standing);
        Arc::new(object)
    }

    /// Build the object of `row` for a write that changes the row in
    /// place: the object takes the place of the one the holder holds for
    /// the row, and keeps that object's KV transfer engine state.
    ///
    /// The mark of a re-read that did not complete crosses the write: the
    /// re-read is owed to the engine, whatever the row states. Where the
    /// row states the id in force on the standing object, the object
    /// shares that object's state, as a lay that writes no row shares it
    /// ([`Self::build_again`]): an id a probe of the standing object reads
    /// behind the lay reaches the object laid, and the tell behind the
    /// next probe that passes writes the row with it. A patch states that
    /// id, read back off the object, and so does a registration that is
    /// silent of it at a door.
    ///
    /// Where the row states another id, or none, its writer's word stands.
    /// The object holds the row's id in a state of its own, with the mark
    /// as it stands at the lay. It is marked too where the standing object
    /// holds an id no row states ([`untold_engine_id`]): that id leaves
    /// with the object, and no tell would write it. A marked object's next
    /// probe that passes reads the engine again, and the tell writes what
    /// that read finds.
    fn build_in_place(&self, row: &WorkerRow) -> Arc<dyn Worker> {
        let standing = self.object_of(row.id);
        let standing = standing
            .as_deref()
            .and_then(|object| object.as_any().downcast_ref::<BasicWorker>());
        let Some(standing) = standing else {
            return self.build(row);
        };
        let mut object = self.built(row);
        let in_force = standing.kv_engine_id().filter(|id| !id.is_empty());
        if object.kv_engine_id() == in_force {
            object.share_kv_engine_state(standing);
        } else {
            // An id in force that no row states leaves with the standing
            // object: the engine is read again for it.
            let owed = !standing.kv_engine_id_confirmed() || untold_engine_id(standing).is_some();
            object.set_kv_engine_id_confirmed(!owed);
        }
        Arc::new(object)
    }

    /// Build `row`'s object from its facts, with what the host handed the
    /// holder for it.
    fn build(&self, row: &WorkerRow) -> Arc<dyn Worker> {
        Arc::new(self.built(row))
    }

    /// [`Self::build`]'s object ahead of its place behind a shared
    /// handle: a lay that shares a standing object's state writes it
    /// there ([`Self::build_again`]).
    fn built(&self, row: &WorkerRow) -> BasicWorker {
        // A row one gateway alone reaches is built unchecked where the
        // host asked for it: nothing here can dial its worker.
        let reached = !self.host_local_unchecked || row.facts.reachable_from == Reachability::Any;
        let mut worker = if reached {
            builder(row, &self.model_aliases)
        } else {
            unchecked(row, &self.model_aliases)
        };
        // The thresholds the host's own monitor judges the object by: the
        // row's own, each over the host's default for its signal. An
        // external row takes no default, as a gateway's external worker
        // takes none, and no row takes one while the host's document
        // switches the default off.
        if let Some(defaults) = self.overload_defaults {
            worker = worker.overload(thresholds(&row.facts.overload));
            if !external(&row.facts.engine_kind) && self.defaults_on.load(Relaxed) {
                worker = worker.overload_defaults(defaults);
            }
        }
        // The host's own breaker settings, where it handed them: a row
        // states none of its own.
        if let Some(settings) = &self.breaker {
            worker = worker.circuit_breaker_config(settings.clone());
        }
        // The registry's signal sender: the object says its connect signal
        // and each move of its liveness veto to the collector's loop.
        let mut worker = worker.connect_signal_tx(self.registry.connect_signal_sender());
        if let Some(connector) = &self.connector {
            worker = worker.engine_connector(Arc::clone(connector));
        }
        // What the host handed the holder for the rows its own discovery
        // made: its found credential. A row of any other maker takes none.
        let found = matches!(&row.maker, Registrant::Provider(by) if by.provider() == DISCOVERY);
        if let Some(credential) = self.found.as_ref().filter(|_| found) {
            worker = worker.api_key(credential.clone());
        }
        // The one cache the object's HTTP client comes from: the found
        // clients for a row the host's own discovery made, where the host
        // handed them, else the host's own where the row dials over HTTP. A
        // row states no pool of its own. It states the HTTP version its
        // worker answered, and a cache built for HTTP/2 upstreams dials by
        // it: the host's own switch stands over the row's word.
        let found_clients = self.found_clients.as_ref().filter(|_| found);
        let host_clients = || self.http_clients.as_ref().filter(|_| dials_http(row));
        if let Some(clients) = found_clients.or_else(host_clients) {
            let http2 = clients.upstream_http2() && answers_http2(row);
            match clients.slot(&HttpPoolConfig::default(), http2) {
                Ok(slot) => worker = worker.http_client_slot(Arc::new(slot)).http2(http2),
                Err(reason) if found_clients.is_some() => warn!(
                    worker = ?row.id,
                    reason,
                    "the HTTP client of a found worker was not built: its object dials with \
                     the worker crate's own"
                ),
                Err(reason) => say_no_host_client(&reason),
            }
        }
        worker.build()
    }

    /// Put `object` in the registry as `row`'s: registered under a new id
    /// where the row's URL holds no object, else in the place of the one
    /// that stands there, under its id and with its running state. An
    /// object another row holds under the URL goes by `old` ([`OldLife`]).
    /// A key's next life takes its place too: the row's id is new, and the
    /// object stands under the id the registry gave the address. Under
    /// every other write it is dropped first: a row takes the place of its
    /// own object alone. Where the registry holds nothing under the URL by
    /// then, the object is registered under a new id.
    ///
    /// The object a next life is laid in the place of hands it its status
    /// and its probe counts with the running state. So a next life that
    /// starts pending is admitted anew in the registry's own write
    /// ([`OldLife::HandsOnAnew`]). Under the standing object's mutation
    /// lock its probes are counted anew and it reads pending, unless a
    /// drain marks it, and the replacement the registry tells reads so. A
    /// drain's mark that the row does not tell is cleared in that write
    /// too, with no event, as at every hand-on ([`Self::put_beside`]). No
    /// probe of the old life lands between: the two are one write, and
    /// from it on such a probe's outcome is stale. The requests that run
    /// on the address and its breaker stand. Whether the next life starts
    /// pending is read off the object as it was built.
    ///
    /// The store's rule starts another worker's next life pending, and one
    /// behind a drain. The same worker's next life starts in the status
    /// that stood: where that is not pending it is laid as it was handed,
    /// and its counts stand, as under a row changed in place. The writer
    /// lays the status the row tells behind this put once more
    /// ([`Self::copy_status`]), as the store's word. The store's table is
    /// told nothing here: it holds the next life's row already.
    ///
    /// A row holds one object. Where the row's own object stands under
    /// another URL, that one is dropped first too. A cut that names an id
    /// again under another address lays its rows in order: the first's
    /// object ends, and the last stands until a later row of the cut takes
    /// its address.
    ///
    /// A row its host does not dial is put as its entry alone, and the
    /// registry is written nothing ([`Self::put_alone`]).
    ///
    /// The entry keeps the handle of the object's count beside it
    /// ([`host_count::of`]). An object laid in another's place counts on a
    /// running state of its own until the registry's write hands it the
    /// standing object's: a lease booked on it ahead of that write would
    /// lose its step there. So the entry answers the standing object's
    /// count until that write returned, and the object's own behind it.
    /// The standing object is the one the holder laid, or one another
    /// writer left under the URL: the registry names that one. An object
    /// under a new id answers its own at once. Where the registry's write
    /// unwinds, the entry keeps the standing object's count. Where the
    /// registry says it did not hand the running state on (its warning
    /// line), a lease booked between the two writes stays on the standing
    /// object's count for its life.
    fn put(&self, row: &WorkerRow, object: Arc<dyn Worker>, old: OldLife) {
        // Read off the object as built: behind the registry's write it
        // reads the status it was handed.
        let anew = old == OldLife::HandsOn && object.status() == ObjectStatus::Pending;
        let old = if anew { OldLife::HandsOnAnew } else { old };
        self.put_beside(row, object, RowRemainder::of(row), old);
    }

    /// [`Self::put`] with what the entry keeps beside the object handed
    /// in: `beside`. A put behind a write of the row states it of that
    /// row. A lay that writes no row hands the standing entry's own
    /// statement of the models ([`Self::state_overload_switch`]).
    ///
    /// `old` says what the put does with an object another row holds
    /// under the URL ([`OldLife`]). Where that object stays, its entry
    /// alone leaves here. The put then finds an object the holder holds no
    /// entry for, and the registry's write lays `object` in its place.
    /// That write is the one a registration of the URL makes: a removal's
    /// drain of the old row's object does not take the new row's with it.
    /// A row admitted anew over its own object is written so too, at a
    /// watcher's snapshot ([`Self::lay`]): a drain's mark on that object
    /// is cleared in the replacement. Its own object is the one the
    /// holder laid for it, where the registry holds that very object
    /// still. A mark stands through the write on an object that another
    /// writer laid in its place under the id, and on one that such a
    /// writer left under a URL the holder held no entry for.
    /// A row that tells `Draining` itself is written as every other put
    /// is: the mark stands. `object` takes the standing status with the
    /// running state, so a status the row tells anew is told behind the
    /// replacement, by the writer of the row's status. A next life admitted
    /// anew ([`OldLife::HandsOnAnew`]) reads pending in the registry's own
    /// write, by the registration that starts a worker anew.
    fn put_beside(
        &self,
        row: &WorkerRow,
        object: Arc<dyn Worker>,
        beside: RowRemainder,
        old: OldLife,
    ) {
        // The id first, then the entry, then the registry's write: its
        // event finds the entry.
        let mut id = self.registry.reserve_id_for_url(&row.facts.key);
        // A key's next life finds its old life's object under the URL:
        // that one ends first, or its entry alone leaves where it hands
        // its running state on. The trees are told the address where the
        // object ends, and where the next life left a list of its old
        // life's or moved another fact of its row than its models
        // ([`Held::tell_a_list_left`]).
        let others = |other: &RowRevision| other.row != row.id;
        let mut handed = None;
        if let Some(other) = self.standing(&id).filter(others) {
            if old == OldLife::Ends {
                self.end(other.row);
                id = self.registry.reserve_id_for_url(&row.facts.key);
            } else {
                handed = self.object_of(other.row);
                let mut held = self.held.write();
                #[cfg(feature = "controller")]
                held.tell_a_list_left(other.row, &object, &row.facts);
                held.leave(other.row);
            }
        }
        // A row this host does not dial stands as its entry alone.
        if !self.dials_row(row.facts.reachable_from) {
            self.put_alone(row, object, beside);
            return;
        }
        // The row's own object under another URL leaves first too.
        if self.object(row.id).is_some_and(|own| own != id) {
            self.end(row.id);
        }
        // The word of the status's time: the standing object's where this
        // one is laid in its place, and a new one from the status the
        // object was built in where the row is laid first.
        let since = {
            let entries = self.held.read();
            entries
                .rows
                .get(&id)
                .map(|standing| &standing.since)
                .cloned()
        };
        let since = since.unwrap_or_else(|| Arc::new(Since::new(object.status(), Instant::now())));
        let laid = Laid {
            remainder: Arc::new(beside),
            object: Arc::clone(&object),
            count: host_count::of(&object),
            since,
        };
        // An object another writer left under the URL: the holder holds no
        // entry for it, and the registry's write replaces it all the same.
        // The registry is asked for it ahead of the entries' lock.
        let left = if self.standing(&id).is_some() {
            None
        } else {
            self.registry.get(&id).as_ref().map(host_count::of)
        };
        let standing = {
            let mut entries = self.held.write();
            // The ranks first: a row laid again leaves the rank its
            // standing object dials.
            entries.state(row);
            // The object the registry's write replaces is the one that
            // stands under the id: its count answers until that write.
            let count = entries.rows.get(&id).map(|standing| &standing.count);
            let first = Laid {
                remainder: Arc::clone(&laid.remainder),
                object: Arc::clone(&object),
                count: Arc::clone(count.or(left.as_ref()).unwrap_or(&laid.count)),
                since: Arc::clone(&laid.since),
            };
            entries.replace(row.id, Some((id.clone(), first)))
        };
        // A drain's mark the row does not tell is cleared where another
        // row's object hands on: it is a removal's, pinned to the object
        // laid over. A row admitted anew over its own object leaves the
        // mark behind too: it stood for the life before, told or written
        // by a removal, and the row is laid as another worker. Its own
        // object is the one the holder laid, where the registry holds
        // that very object still. Another writer's replacement under the
        // id leaves the holder's entry behind it: a mark on that writer's
        // object stands, and the status the row tells follows the write.
        // The registry is asked ahead of its write, as it is for an object
        // left under the URL. A writer whose replacement lands between
        // the two is met as the object it replaced. A row its controller
        // tells draining keeps the shared status as it stands, so no
        // status is told of it. A next life admitted anew is registered
        // as another worker: the registry counts its probes anew and lays
        // pending under the lock of its replacement.
        let told_draining = object.status() == ObjectStatus::Draining;
        let registered = |standing: &Laid| {
            let stands = self.registry.get(&id);
            stands.is_some_and(|stands| Arc::ptr_eq(&stands, &standing.object))
        };
        let anew = old == OldLife::HandsOnAnew;
        let anew_over_own = anew && standing.as_ref().is_some_and(registered);
        let clear_drain = (handed.is_some() || anew_over_own) && !told_draining;
        let laid_over = Arc::clone(&object);
        if old == OldLife::HandsOnAnew {
            self.registry
                .register_or_replace_starting_anew(laid_over, clear_drain);
        } else if clear_drain {
            self.registry.register_or_replace_clearing_drain(laid_over);
        } else {
            self.registry.register_or_replace(laid_over);
        }
        // The status the object stands in behind the registry's write: the
        // one it was built in, or the one it took from an object it was
        // laid in the place of. A word that names another is dated here.
        self.date_status(&id, object.revision(), Since::follow);
        if let Some(standing) = &standing {
            self.release_verdict(&standing.object, &object);
        }
        if let Some(handed) = &handed {
            self.release_verdict(handed, &object);
        }
        if standing.is_some() || left.is_some() {
            // Behind the registry's write the object counts on the running
            // state it took there: the entry answers its own count.
            self.held.write().replace(row.id, Some((id, laid)));
        }
    }

    /// [`Self::put_beside`] for a row its host does not dial, by the
    /// gateway a watcher told the holder ([`Self::follow_as`]): the entry
    /// alone. The registry is written no object, so no list of the host
    /// holds the worker and no event of the registry tells it.
    ///
    /// What stands for the row leaves first, its object in the registry
    /// with it. A row that turned away from this host takes its worker out
    /// of the host's lists here. An object another writer left under the
    /// URL leaves too, where a lay would take its place: the row states
    /// who dials the address.
    ///
    /// The entry then stands under the id the registry reserves for the
    /// row's URL, with `object` as the row's record. The row before a
    /// later change is read back from it, as from every entry, so the
    /// store takes that change. A row that turns to this host is put in
    /// the entry's place, and its object registered under that id.
    ///
    /// The entry states no rank and takes no lane in the KV tables
    /// ([`Held::state`]): its engine sends this host no batch. Its object
    /// is never dialed, bound or probed. A build starts none of the three,
    /// and what does (a route, a health loop, a load monitor) finds its
    /// workers in the registry.
    fn put_alone(&self, row: &WorkerRow, object: Arc<dyn Worker>, beside: RowRemainder) {
        self.end(row.id);
        let mut id = self.registry.reserve_id_for_url(&row.facts.key);
        if self.registry.remove(&id).is_some() {
            id = self.registry.reserve_id_for_url(&row.facts.key);
        }
        let laid = Laid {
            remainder: Arc::new(beside),
            count: host_count::of(&object),
            since: Arc::new(Since::new(object.status(), Instant::now())),
            object,
        };
        self.held.write().replace(row.id, Some((id, laid)));
    }

    /// Release the overload verdict `laid` took over from `standing`, the
    /// object it was laid in the place of, where a load report judges
    /// `standing` and none judges `laid`: `standing` states a threshold and
    /// `laid` states none.
    ///
    /// The registry releases a verdict ahead of its swap, and outside the
    /// lock its overload writers hold. A report that lands between the two
    /// sets the flag again, on the running state both objects share. An
    /// object that states a threshold is judged again at its worker's next
    /// report. One that states none is judged by no report, so the flag
    /// would stand on it until its worker left.
    ///
    /// What follows leans on the registry's one writer of the flag
    /// ([`WorkerRegistry::set_worker_overloaded`]): each write is made
    /// under that lock and behind its test that the registry holds the
    /// handle still, and a call returns ahead of the lock where the flag
    /// holds the word asked already.
    ///
    /// Behind the swap that test drops a write through `standing`. One
    /// writer can hold the lock from ahead of the swap still, its write not
    /// made yet. So a write through `standing` goes first, of the word the
    /// flag does not hold: the registry drops it, behind that writer. Where
    /// the flag moved ahead of it, that writer has written. Either way the
    /// release that follows is the last word on the flag.
    ///
    /// The routine leaves when the registry releases and swaps under one
    /// hold of that lock.
    fn release_verdict(&self, standing: &Arc<dyn Worker>, laid: &Arc<dyn Worker>) {
        let judged = |object: &Arc<dyn Worker>| object.metadata().overload.is_enabled();
        if !judged(standing) || judged(laid) {
            return;
        }
        // The swap went through: the registry holds `laid`, and no longer
        // `standing`.
        let held = self.registry.get_by_url(laid.url());
        if !held.is_some_and(|held| Arc::ptr_eq(&held, laid)) {
            return;
        }
        self.registry
            .set_worker_overloaded(standing, !standing.is_overloaded());
        self.registry.set_worker_overloaded(laid, false);
    }
}

/// A removal of the row `id` in its two steps: `told`, the store's write
/// of it, then `behind`, what the removal does behind the store's yes.
/// Answers what `told` answers. Where `told` answers yes, `behind` runs.
/// Where a step unwinds, the store is asked for the row. Where it holds
/// the row no more, `behind` runs, a second time where it had begun. A
/// fault of that read or that run stops there ([`contained`]): its payload
/// is released in the holder's turn, and what the run had not done stays
/// undone. Once that release returns, the caught unwinding is resumed.
///
/// The read takes the store's membership lock and lets it go. `behind`
/// runs there as it runs behind a yes: in the holder's turn, and under no
/// lock of the two steps, whose frames have unwound.
///
/// The removal is counted in `leaving` ahead of `told`
/// ([`Objects::leaving`]). It is counted out where `behind` returned, and
/// where the row stands: `told` answered no, or the store holds the row
/// behind an unwinding. A removal whose `behind` did not return stays
/// counted.
fn leave_whole(
    store: &MemoryStore,
    leaving: &AtomicU32,
    id: WorkerId,
    told: impl FnOnce() -> bool,
    behind: impl Fn(),
) -> bool {
    leaving.fetch_add(1, Release);
    let steps = || {
        let taken = told();
        if taken {
            behind();
        }
        taken
    };
    match catch_unwind(AssertUnwindSafe(steps)) {
        Ok(taken) => {
            leaving.fetch_sub(1, Release);
            taken
        }
        Err(unwinding) => {
            contained(|| {
                if !store.holds(id) {
                    behind();
                }
                leaving.fetch_sub(1, Release);
            });
            resume_unwind(unwinding)
        }
    }
}

#[cfg(feature = "in-process")]
impl Objects<Members> {
    /// `generation`'s workers of `role`, in the registry's order, lent with
    /// the cell beside them and with what the holder's rows say of each
    /// ([`FixedFacts`]): for a host that decides over the registry's worker
    /// lists. A single request's list is the workers of [`Role::Single`]
    /// alone. A host takes a model's generation from the registry
    /// ([`WorkerRegistry::model_generation`]).
    ///
    /// A generation's lists are cut at its first ask, once, by one pass
    /// over its members and one read of the holder's rows, whoever
    /// published it: the holder's own write, or another writer of the
    /// registry. Asks that meet there wait for that one pass. Every later
    /// ask is one read. A generation keeps what its first ask read for as
    /// long as it stands, and a membership change publishes another.
    ///
    /// A fact these lists carry moves within a row's life: a registration
    /// that states another image bit or another demand fact changes the
    /// row in place. The holder then lays the row's new object in the
    /// standing one's place in the registry, which publishes a generation,
    /// and that generation's first ask reads the facts as written. So the
    /// first decision behind the write's answer reads them, and the store
    /// publishes nothing for the write. A raw store write that moves either
    /// publishes where a cut laid whole lays the row again.
    ///
    /// A member the holder holds no row's object for is left out of the
    /// lists and counted ([`Self::unstated`]). So every worker lent states
    /// its row's id, and a decision's target names a worker by that id and
    /// by its place in the list lent, not among the generation's members.
    ///
    /// The first ask of a generation reads the registry's id of each
    /// member, and then the holder's entry once, under its read lock and
    /// with no other lock taken under it. The holder asks no list and
    /// calls nothing of the engine while it writes its entry. So an ask
    /// and a membership change can wait on each other for the length of
    /// the entry's lock, and never in a cycle: neither holds a lock while
    /// it takes the other's.
    #[must_use]
    pub fn lent<'a>(&self, generation: &'a Members, role: Role) -> LentList<'a> {
        generation.lent(role, |members| self.fixed_facts(members))
    }

    /// Who can dial each worker of the list [`Self::lent`] lends for
    /// `role`: the wires the worker's row states and the gateways that
    /// dial it, at the worker's place in that list. A host that decides
    /// for one gateway reads it for the places that gateway may take.
    ///
    /// The reach is cut with the generation's lists, by the same pass and
    /// the same read of the holder's rows, at the generation's first ask
    /// of either. So it holds as many workers as the list lent, in the
    /// list's order, and a decision that takes both of one generation
    /// reads the two as one pass saw them.
    ///
    /// Who dials a worker moves within a row's life. The holder lays the
    /// row again there, and its new object publishes a generation whose
    /// reach is cut anew.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn reach<'a>(&self, generation: &'a Members, role: Role) -> &'a ListReach {
        generation.reach(role, |members| self.fixed_facts(members))
    }

    /// The hash ring over the workers of `generation`, as a gateway lays
    /// its own over a model's workers ([`MembersRing`]): the workers of
    /// the lists [`Self::lent`] lends, each once, and each named by the id
    /// its row states. A host that decides for gateways lends it to the
    /// decision of a request whose gateway states its place on that ring.
    ///
    /// The ring is laid at the generation's first ask of it, once, behind
    /// the cut of the generation's lists: a generation none of whose
    /// requests states a place lays none. A membership change publishes
    /// another generation, whose ring is laid anew.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn ring<'a>(&self, generation: &'a Members) -> &'a MembersRing {
        generation.ring(|members| self.fixed_facts(members))
    }

    /// How many of the holder's rows name an engine family, and how many
    /// a zone, that `lists` do not hold: `engines`, then `zones`. A family
    /// is a row's runtime name as the holder reads it ([`runtime`]), so
    /// the spellings it knows of one runtime are one family. Lists that
    /// name no family and no zone leave no row outside them, and no row is
    /// read under them.
    ///
    /// Counted where it is read, at a scrape, with no turn taken and no
    /// lock of the store. The read lock of the holder's own table is held
    /// for one hold of each row ([`Self::every_remainder`]), and the names
    /// are read behind it.
    #[cfg(feature = "controller")]
    pub(crate) fn outside(&self, lists: &ViewLists) -> [u32; 2] {
        let mut outside = [0_u32; 2];
        if !lists.names_a_family_or_zone() {
            return outside;
        }
        let names_a_family = lists.names_a_family();
        for row in self.every_remainder() {
            let family = if names_a_family {
                runtime(&row.engine_kind)
            } else {
                ""
            };
            let (engine, zone) = lists.outside(family, row.zone.as_deref());
            for (count, out) in outside.iter_mut().zip([engine, zone]) {
                *count += u32::from(out);
            }
        }
        outside
    }

    /// A hold of every row's remainder, taken under the read lock of the
    /// holder's table: one count a row, and no name is read there. A
    /// writer of a row waits for these holds. So does a decision's read
    /// of the table that comes behind that writer: the lock lets no
    /// reader pass a writer that waits.
    #[cfg(feature = "controller")]
    pub(crate) fn every_remainder(&self) -> Vec<Arc<RowRemainder>> {
        let held = self.held.read();
        let rows = held.objects.values();
        rows.map(|(_, laid)| Arc::clone(&laid.remainder)).collect()
    }

    /// How many members were left out of the lists so far: a worker
    /// another writer registered, or one whose row's object was replaced
    /// or dropped between its generation's publish and that generation's
    /// first ask.
    pub fn unstated(&self) -> u64 {
        self.unstated.load(Relaxed)
    }

    /// What `row` states for a request's hard demands, as a list lent
    /// carries it: the row's statement whole. A controller's holder
    /// states its own number for the runtime of a row that states none
    /// ([`Self::numbering_wires`]).
    fn demands_of(&self, row: &RowRemainder) -> DemandFacts {
        let mut demands = row.demand_facts;
        if self.numbers_wires && demands.runtime == 0 {
            demands.runtime = wire_number(&row.engine_kind, row.wire_modes);
        }
        demands
    }

    /// What the holder's rows say of each of `members`, in their order:
    /// whether the worker takes images, the row's id, what the worker
    /// states for a request's hard demands, and who can dial the worker.
    /// Whether it takes images is its row's word, but for a decode of a
    /// runtime that a gateway's own encode stage holds to no such word:
    /// that decode is lent as one that takes images ([`lends_images`]).
    /// Whether it takes a realtime session is asked of its object, by the
    /// worker crate's own test: no row states that fact beside its labels.
    /// `None` for a member the holder holds no row's object for, which is
    /// counted.
    fn fixed_facts(&self, members: &[Arc<dyn Worker>]) -> Box<[Option<Stated>]> {
        // The registry's ids first: the entry's lock is not held across a
        // read of the registry.
        let id_of = |member: &Arc<dyn Worker>| self.registry.get_id_by_url(member.url());
        let ids: Vec<Option<ObjectId>> = members.iter().map(id_of).collect();
        let held = self.held.read();
        let stated = members.iter().zip(ids).map(|(member, id)| {
            let laid = id.and_then(|id| held.rows.get(&id));
            let laid = laid.filter(|laid| Arc::ptr_eq(&laid.object, member));
            if laid.is_none() {
                self.unstated.fetch_add(1, Relaxed);
            }
            laid.map(|laid| Stated {
                facts: FixedFacts {
                    vision: lends_images(
                        *member.worker_type(),
                        member.metadata().spec.runtime_type,
                        laid.remainder.vision,
                    ),
                    id: Some(laid.remainder.standing.row),
                    // What the row states (`demands_of`), but for one fact
                    // no registration's block states: whether the worker
                    // takes a realtime session is its object's own answer.
                    demands: DemandFacts {
                        realtime: member.is_realtime_capable(),
                        ..self.demands_of(&laid.remainder)
                    },
                },
                reach: Reach::of(&laid.remainder),
            })
        });
        stated.collect()
    }
}

#[cfg(feature = "in-process")]
impl Objects<Members> {
    /// The pair classes of `generation`'s prefill and decode lists under
    /// the pairing mode `mode`: each worker's class by its place in the
    /// list AS LENT ([`Self::lent`]), and the table of the classes that
    /// pair. A member the lists leave out has no place and no class: a
    /// caller numbers nothing by the generation's own members.
    ///
    /// The verdicts are the store's own pairing rule and no other
    /// ([`PairClasses::derive`]), over one member for each lent worker,
    /// made of what the worker's row states: its wires, its engine kind and
    /// its pairing descriptor. A row that states no descriptor is read by
    /// what its worker object offers a partner
    /// ([`pairing_descriptor`](super::pairing_descriptor)): the object was
    /// built of the row, so those are the pairing facts of the row's labels
    /// and engine kind, as a gateway reads them of its own worker. A
    /// descriptor a row states is read whole, with one exception. The
    /// prepared-input contract is read of the worker object alone: where
    /// the object states none the worker has none, whatever its row's
    /// descriptor states. So a descriptor can neither hide, replace nor
    /// outlive the contract its worker states. A controller's door lays
    /// no descriptor in a row, so its workers pair by their labels.
    ///
    /// A lent worker whose row's object was replaced or ended before a set
    /// is derived pairs with nobody in that set: class `0`. A set that
    /// stands is not derived again for a worker that goes later. The
    /// generation is the registry's old one by then, and its classes stand
    /// as its lists do.
    ///
    /// The rule is handed a row's engine kind as the worker crate reads
    /// the name, and as the row wrote it where that crate does not know
    /// the name.
    ///
    /// A generation keeps one set of classes a pairing mode, derived at
    /// the first ask under the mode. What a set is derived from does not
    /// move under a generation: a write that moves a row's wires, its
    /// engine kind, its labels or its descriptor gets the row a new object,
    /// in place or as another life, and a new object publishes another
    /// generation.
    /// The first ask derives the set behind the cut of the lists: it reads
    /// the holder's entry once, under its read lock, and runs the rule
    /// with that lock let go. Its work grows with the two lists and with
    /// the pairs of offers that differ among them. Every later ask under
    /// the mode is one read and takes no lock, and a decision under way
    /// keeps the set it read.
    ///
    /// The holder calls nothing of the engine while it writes its entry,
    /// and an ask holds no lock while it takes the entry's.
    #[must_use]
    pub fn pair_classes<'a>(&self, generation: &'a Members, mode: Pairing) -> &'a PartnerClasses {
        generation.pair_classes(mode, || self.derive_pairs(generation, mode))
    }

    /// The classes of `generation`'s two lists as lent, derived now.
    ///
    /// One side alone is no pair: where a list lends no worker whose row's
    /// object stands, no member is made and the rule does not run, and
    /// every worker of both lists takes class `0`.
    fn derive_pairs(&self, generation: &Members, mode: Pairing) -> PartnerClasses {
        /// A row as the rule reads it: by `own`, what the rule reads of the
        /// row's worker object in place of the descriptor the row states,
        /// else by that descriptor, and by its engine kind as [`runtime`]
        /// hands it.
        fn member<'a>(
            row: &'a Arc<RowRemainder>,
            own: Option<&'a PairingDescriptor>,
        ) -> Member<'a> {
            let descriptor = own.or(row.pairing.as_deref());
            Member::new(
                row.standing.row,
                row.wire_modes,
                runtime(&row.engine_kind),
                descriptor,
            )
        }
        let lists = [Role::Prefill, Role::Decode].map(|role| self.lent(generation, role));
        let stated = self.remainders(lists);
        if stated.iter().any(|side| side.iter().all(Option::is_none)) {
            let nobody = |side: usize| vec![0; stated[side].len()].into();
            return PartnerClasses::derived(
                nobody(0),
                nobody(1),
                Default::default(),
                Default::default(),
            );
        }
        // What the rule reads of each lent worker where a pairing fact is
        // its object's to state: every fact of a row that states no
        // descriptor, and the prepared-input contract of every row. The
        // object was built of the row, so these are the row's labels and
        // engine kind under the worker's own rule.
        let own = [0, 1].map(|side| {
            let read = |(worker, row): (&Arc<dyn Worker>, &Option<Arc<RowRemainder>>)| {
                left_to_object(row.as_ref()?.pairing.as_deref(), worker.as_ref())
            };
            let side = lists[side].workers.iter().zip(&stated[side]);
            side.map(read).collect::<Vec<_>>()
        });
        let members = [0, 1].map(|side| {
            let rows = stated[side].iter().zip(&own[side]);
            rows.filter_map(|(row, own)| Some(member(row.as_ref()?, own.as_deref())))
                .collect::<Vec<_>>()
        });
        let derived = PairClasses::derive(&members[0], &members[1], mode);
        let stands = |side: usize| stated[side].iter().map(Option::is_some);
        derived.by_place(stands(0), stands(1))
    }

    /// What an encode request's decision reads beside `generation`'s
    /// encoder list and beside its prefill list: what the encode side
    /// reads of each encoder and the encode class each prefill names, by a
    /// worker's place in its list AS LENT ([`Self::lent`]). Each column
    /// holds one entry a worker of its list, whatever the workers state,
    /// so a host hands both with the lists as they are
    /// ([`EncodeLists::facts`](crate::engine::EncodeLists::facts),
    /// [`EncodeLists::prefill_classes`](crate::engine::EncodeLists::prefill_classes)).
    ///
    /// The classes are the engine's encode rule and no other
    /// ([`EncodeClasses::derive`]), over one member for each lent worker
    /// in its list's order, made of what the worker's row states: its
    /// engine kind and its end of the encode handoff. So a place of the
    /// rule is a place of the list lent. A lent worker whose row's object
    /// was replaced or ended before the columns are derived states no end
    /// there: an encoder of class `0`, which takes no item, and a prefill
    /// no encoder hands to.
    ///
    /// The rule is handed a row's engine kind as the pair rule is
    /// ([`Self::pair_classes`]).
    ///
    /// The rule runs over whatever is lent. Where no prefill is lent, an
    /// encoder keeps the class of its end, and the pair's own decision
    /// answers for the side that is missing.
    ///
    /// A generation keeps one pair of columns, derived at the first ask
    /// as a set of its pair classes is ([`Self::pair_classes`]): behind
    /// the cut of the lists, with one read of the holder's entry under its
    /// read lock, and the rule run with that lock let go. What they are
    /// derived from does not move under a generation: a write that moves a
    /// row's engine kind or its encode offer gets the row a new object,
    /// and a new object publishes another generation. Every later ask is
    /// one read and takes no lock.
    #[must_use]
    pub fn encode_columns<'a>(&self, generation: &'a Members) -> &'a EncodeColumns {
        generation.encode_columns(|| self.derive_encode(generation))
    }

    /// The encode columns of `generation`'s two lists as lent, derived now.
    fn derive_encode(&self, generation: &Members) -> EncodeColumns {
        /// The offer the rule reads of a lent worker: its row's, and for a
        /// worker no row stands for `none`, the offer that states nothing.
        fn offer<'a>(row: Option<&'a Arc<RowRemainder>>, none: &'a EncodeOffer) -> &'a EncodeOffer {
            row.map_or(none, |row| &row.encode)
        }
        /// A lent worker as the rule reads it: its row's engine kind as
        /// [`runtime`] hands it, and its offer. A worker no row stands for
        /// is of an unknown runtime.
        fn member<'a>(
            row: Option<&'a Arc<RowRemainder>>,
            none: &'a EncodeOffer,
        ) -> EncodeMember<'a> {
            EncodeMember {
                runtime: row.map_or("", |row| runtime(&row.engine_kind)),
                offer: offer(row, none),
            }
        }
        let lists = [Role::Encode, Role::Prefill].map(|role| self.lent(generation, role));
        let [encoders, prefills] = self.remainders(lists);
        let none = EncodeOffer::default();
        let classes = EncodeClasses::derive(
            encoders.iter().map(|row| member(row.as_ref(), &none)),
            prefills.iter().map(|row| member(row.as_ref(), &none)),
        );
        let offers = encoders.iter().map(|row| offer(row.as_ref(), &none));
        let prefill_classes = (0..prefills.len()).map(|at| classes.prefill_class(at));
        EncodeColumns::new(classes.encoder_facts(offers), prefill_classes.collect())
    }

    /// What the row of each worker of `lists` states, at the worker's
    /// place in its list, where the row's object still stands for the
    /// worker: one read of the holder's entry, under its read lock, which
    /// is let go before a rule runs over what was read.
    fn remainders<const N: usize>(
        &self,
        lists: [LentList<'_>; N],
    ) -> [Vec<Option<Arc<RowRemainder>>>; N] {
        let held = self.held.read();
        lists.map(|list| {
            let facts = list.facts.unwrap_or_default();
            let row = |(worker, fact): (&Arc<dyn Worker>, &FixedFacts)| {
                let (_, laid) = held.objects.get(&fact.id?)?;
                Arc::ptr_eq(&laid.object, worker).then(|| Arc::clone(&laid.remainder))
            };
            list.workers.iter().zip(facts).map(row).collect()
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/objects/tests/mod.rs"]
pub(super) mod tests;
