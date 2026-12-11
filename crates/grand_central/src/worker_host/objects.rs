//! The holder of a replica's worker objects: every writer of a row writes
//! through it, and it writes the registry.
//! - A leader's door writes a row through it, and the store follows
//!   ([`mod@write`]).
//! - A standby's applier hands it each event of its leader's stream
//!   ([`mod@standby`]).
//! - On a replica that leads, an object's status leads its row's: it is
//!   written on the object, then the store is notified ([`mod@status`],
//!   which states its lock order).
//! - A door reads the current row off it ([`mod@read`]).
//!
//! A host can ask it to build objects with its load monitor's overload
//! thresholds, and cards with the host's own names for their model.
//!
//! A host that follows a controller, once its watcher names the host's
//! gateway, holds a row another gateway dials as an entry alone, with no
//! object in the registry ([`Objects::follow_as`]).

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

/// How a status write dates its row's [`Since`]: [`Since::follow`] after a
/// write of one status, [`Since::anew`] after a cut laid whole.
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

/// A row and its standing object, as four shared pointers: a copy names the
/// same remainder, object, count and status time.
#[derive(Clone)]
struct Laid {
    /// What of the row the object does not hold as stated, with the row's
    /// id and the revision the object was built from.
    remainder: Arc<RowRemainder>,
    object: Arc<dyn Worker>,
    /// The object's own count, which a lease on the row's worker steps and
    /// a store's reader is answered ([`Objects::count_of`]). Made once
    /// where the object is laid ([`host_count::of`]).
    ///
    /// An object laid in another's place counts on a running state of its
    /// own until the registry's write hands it the standing object's: a
    /// lease booked on it before that write would lose its step. So the
    /// entry answers the standing object's count until that write returns,
    /// and the object's own after it ([`Objects::put`]). The standing object
    /// is the one the holder laid, or one another writer left under the URL
    /// (the registry names it). An object under a new id answers its own at
    /// once. Where the registry's write unwinds, the entry keeps the
    /// standing object's count. Where the registry says it did not hand the
    /// running state on (its warning line), a lease booked between the two
    /// writes stays on the standing object's count for its life.
    count: Arc<dyn HostCount>,
    /// Since when the object's status has been current at this replica, as
    /// a controller's read of the health slice reports. Dated after each of
    /// the holder's own status writes ([`Objects::date_status`]). An object
    /// laid in another's place keeps the standing object's, since the
    /// registry hands the status on. No store row holds it.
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
    /// Another object, or none, now stands for the row: it was written
    /// again after the list, and is not the row its pair classes came from.
    Moved,
    /// The revision of the row the lent object was built from.
    At(u64),
}

/// What a put does with the object that another row holds under the put's
/// URL: the old life of the row's key.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OldLife {
    /// It ends first, and the row's object is registered under a new id
    /// with a running state of its own. For a standby's restore and every
    /// write that is not a next life of its row's key.
    Ends,
    /// It stays until the registry's write lays the row's object in its
    /// place, handing on its running state, its status and its probe
    /// counts: requests still running on the address keep counting, and its
    /// breaker stays. A drain's mark the row does not tell is cleared in
    /// that write, with no event. For a key's next life (a leader's write, a
    /// follower's event) and a watcher's snapshot, whose host counts a
    /// request by a guard on its worker's address, whatever id its
    /// controller gives the row.
    HandsOn,
    /// [`Self::HandsOn`], and the same registry write admits the object
    /// anew: under the standing object's mutation lock its probes count
    /// from zero and it reads pending, unless a drain marks it, and the
    /// replacement the registry tells reads so. For a next life that starts
    /// pending ([`Objects::put`]), and every snapshot row that reads pending
    /// as built, under any id ([`Objects::lay`]).
    HandsOnAnew,
}

/// What stands, by each of its keys.
#[derive(Default)]
struct Held {
    /// A row's object id in the registry and its [`Laid`], by row id. It
    /// shares one remainder and one object with `rows` ([`Self::replace`]
    /// writes both), so a reader by row id finds either in one lookup. A
    /// whole row (`Objects::row`), a status copy and a standby's kept
    /// instant go by object id, in two lookups. Hashed as the store's row
    /// table is: a lease's booking reads it ([`Objects::count_of`]).
    /// An entry may stand alone ([`Objects::put_alone`]).
    objects: FxHashMap<WorkerId, (ObjectId, Laid)>,
    /// An object's row, by the object's id in the registry.
    rows: HashMap<ObjectId, Laid>,
    /// A standing object's row, by the object's address in memory
    /// ([`place_of`]). An entry exists exactly while the row's entry holds
    /// that object, so the address names this very object. A reader that
    /// holds an object finds its row in one lookup
    /// ([`Objects::row_standing`]); a replaced object finds none.
    by_object: FxHashMap<usize, WorkerId>,
    /// The rows of each engine's ranks, by the address they dial: what
    /// routes a rank's batch on the engine's one events stream.
    ranks: HashMap<String, Vec<(u16, WorkerId)>>,
    /// The KV tables handed, if any ([`Objects::with_kv_tables`]). A row's
    /// lane is made and retired under this lock ([`Objects`], lock order).
    tables: Option<Arc<KvTables>>,
    /// The host's trees of sent prompts, if handed
    /// ([`Objects::with_sent_trees`]). Notified under this lock
    /// ([`Objects`], lock order).
    #[cfg(feature = "controller")]
    sent: Option<Arc<SentTrees>>,
}

impl Held {
    /// State `row`'s place in the entry, at every lay. The row leaves the
    /// rank its standing object dials and joins the one its facts name; its
    /// KV lane is made, kept or made again as the facts ask.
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

    /// Take row `id` out of every table: its rank, its object's id, that
    /// object's own entry, and its KV lane with the blocks it wrote. Every
    /// leaving row goes through here: at its object's end ([`Self::end`])
    /// and where its next life takes its object's place. The trees are not
    /// notified here: [`Self::end`] and [`Self::tell_a_list_left`] do.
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

    /// What the trees learn of a key's next life laid in the place of row
    /// `id`'s object, before that row leaves ([`Objects::put_beside`]). The
    /// object's address is notified, and the trees' next pass takes it out
    /// as at an end ([`Self::end`]), where `next`, the next life's object,
    /// left a list the old life stands in ([`Self::left_a_list`]), or where
    /// `stated`, the next life's facts, move a fact other than the models
    /// ([`moved_models_alone`]). Else nothing is notified, and the trees keep
    /// what the address was sent.
    ///
    /// Such a fact decides a request's places, so a request that took the
    /// old life may find no place in the next, and the address's entries
    /// would hide another worker's shorter match (a tree's match answers
    /// its deepest node's tenants alone). With no trees it compares nothing.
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

    /// Whether `next`, a key's next-life object, left a list that `old`,
    /// the old life's object, stands in: its role moved, or the registry no
    /// longer lists it under one of the old life's models.
    ///
    /// The old life's lists are the ones its registration wrote; a refresh
    /// of its cards moves none ([`RowRemainder::row_before`]). So they are
    /// read off `stated`, the models the old row stated, not off the cards
    /// its object serves now. A row that stated none stands under its
    /// object's own model: its label's, or the wildcard. The next life is
    /// read as the registry lists a worker ([`worker_model_ids`]): its
    /// cards' ids, or for no card the model its label states.
    ///
    /// The wildcard's list ([`UNKNOWN_MODEL_ID`]) is no model's: a request
    /// that names it is decided over every worker. So an old life listed
    /// there leaves no list by stating its first model.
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

    /// Replace what stands for `row` in all three maps (their one writer):
    /// `laid` under its object's id, or nothing where the row leaves. Both
    /// the row's entry and the object's hold the same two pointers, so a
    /// read by either id finds one remainder and one object. Answers the
    /// entry the write took out.
    ///
    /// [`Self::by_object`] follows the row's entry: the old object's entry
    /// leaves before the new one's is written. A lay in a standing object's
    /// place writes the new object twice, and its entry stays after both.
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

/// An object's address in memory, which names it among the live objects
/// ([`Held::by_object`]).
fn place_of(object: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(object).cast::<()>().addr()
}

/// Whether `next`, a key's next-life facts, state the worker `old` stated
/// with only its models moved. Any other fact may decide a request's
/// places, so each must be equal ([`WorkerFacts::alike_but_models`]): role,
/// wires, who dials the worker, what it states for a hard demand, labels.
/// The incarnation is not compared. Copies nothing: the holder's turn waits
/// for it.
///
/// Labels are compared as an object holds them. A KV transfer engine id
/// with a value is a field of its object, not a label, written by a health
/// loop after registration and read again for a next life, so it is not
/// compared. One with no value stays a label a binding's selector can name,
/// and is compared.
#[cfg(feature = "controller")]
fn moved_models_alone(old: &WorkerFacts, next: &WorkerFacts) -> bool {
    old.alike_but_models(next, |old, next| {
        let held = |(name, id): &(&String, &String)| *name != KV_ENGINE_ID_LABEL || id.is_empty();
        old.iter().filter(held).eq(next.iter().filter(held))
    })
}

/// A replica's worker objects: for every row of the membership store, one
/// object in the registry, and none beside.
///
/// One row is held apart: a row that names another gateway, once a watcher
/// told the holder its own (`follow_as`). The holder keeps that row's
/// entry, the registry holds no object of it, and its id ([`Self::object`])
/// is the one the registry reserved for the row's URL.
///
/// Every writer of a row writes through the holder: a door's write call, a
/// standby's applier, a watcher, and a restore. Each builds the object of a
/// row that arrived, drops the object of a row that went, and replaces,
/// under the same registry id, the object of a row whose facts changed. A
/// new incarnation of a key gets a new object and id. A status change
/// builds no object: an object's status leads its row's.
///
/// - A row that leaves ends its object after the store's write of the
///   leave; the object stays in the registry until then.
/// - A row registered again under the same key and incarnation is another
///   life under the same id at the same revision: its object is built anew.
/// - The holder is the registry's one writer: an object any other writer
///   left under a row's URL is replaced by the row's.
/// - A cut laid whole lays its own rows, then reads the status the table
///   holds for each. A write the store refuses reads no row. A store that
///   took another store's rows whole holds another history, so a cut
///   compares each row's facts, read back off its object, as well as its
///   revision. An entry's revision never moves under an object that stands.
/// - What a `with_*` builder hands reaches the objects built after it: an
///   object that stands keeps what it was built with.
///
/// Every writer of a row's facts (a write call, a standby's applier, a
/// watcher, a restore) holds the holder's turn from its decision to the
/// journal's telling. So a first copy cut in that turn states exactly the
/// rows the journal told at the copy's place. Three writes move the
/// journal's place with no turn of the holder, and a copy stays whole
/// beside each:
/// - a status tell changes no row's facts, and a copy reads the told
///   statuses with the place in one hold of the store's membership lock;
/// - a generation's apply and a term's start change no row.
///
/// A change handed to the store around the holder ([`MemoryStore::follow`])
/// takes no turn either; no product code hands one so. Its row has no
/// object, and no copy holds it, until a cut is laid whole, or until a
/// standby's applier or a watcher lays the next event that tells the row
/// and that the store takes.
///
/// # Lock order
///
/// A door's turn or a document door's lock, then the holder's turn, then a
/// turn of the leases' files, then an object's mutation lock, then the
/// store's membership lock. Nothing that holds the holder's turn takes a
/// door's turn or a document door's lock, and no lock of the store is held
/// over a write of the registry.
///
/// The holder's entries sit behind a lock under which no lock of that
/// order is taken: held only to read or write the entries, under the turn,
/// under an object's mutation lock, or under a turn of the leases' files
/// where the store asks one entry. Every write of it is made under the
/// turn. Under it only the KV tables' own lock or the sent-prompt trees'
/// own lock is taken, each a leaf: the tables never call the holder, and
/// the trees queue an address and walk no tree there.
///
/// # A host's write calls
///
/// [`Self::upsert`], [`Self::patch`], [`Self::remove`], [`Self::connect_row`]
/// and [`Self::drain_row`] are the write side of a host that keeps worker
/// objects, and name no term. A controller's registration calls write
/// through the crate-private entries under them, which take the call's
/// term.
///
/// - Row calls ([`Self::upsert`], [`Self::patch`], [`Self::remove`]) run
///   in the holder's turn, one at a time, and take the store's membership
///   lock inside it. One that lays an object in another's place then tells
///   `store` that object's status as a status call does, inside the turn
///   and after the store's write.
/// - Status calls ([`Self::connect_row`], [`Self::drain_row`]) take no
///   turn: each runs under its object's mutation lock (the registry's lock
///   of one worker) and takes the store's membership lock inside it. So a
///   status call can run beside a row call, or a status call on another
///   object.
/// - A call whose caller read a row that no longer stands so writes
///   nothing. Every call but [`Self::connect_row`] says so in its answer:
///   the caller reads the row again and decides again.
/// - A host numbers each life of a key itself, and a call takes the
///   incarnation its caller states. A key registered again under an
///   incarnation it had stands under its old id at the first revision, so
///   a patch or removal guarded by the earlier life's id and revision lands
///   on it.
/// - No call asks whether its replica leads: the host asks before it calls.
///   A controller's door, whose term can end while a status waits for a
///   lock, writes one through the crate's `connect_row_under` and
///   `drain_row_under`, which ask its word of its term under the object's
///   lock and the store's, and hand the term to the store's journal with
///   the status.
/// - A leader's write through these calls goes to its log, and to its
///   standbys and watchers, as a registration call's does. A host that does
///   not lead must not write: the write lands in its own store alone, its
///   leader's next event no longer fits that store, and the leader's
///   snapshot takes the write back.
///
/// # A host's read calls
///
/// [`Self::read_row`], [`Self::read_row_under`] and [`Self::checkpoint`]
/// are what a host with a holder reads of its rows. Each takes the holder's
/// turn.
///
/// The turn is not reentrant. Code the holder runs inside a turn must call
/// nothing of the holder that takes the turn (these reads, [`Self::upsert`],
/// [`Self::patch`] and [`Self::remove`] among them): such a call never
/// returns. A host's own code runs there too:
/// - the store tells its journal of a row's write inside that write's turn,
///   and the journal's last call of a write,
///   [`crate::store::Journal::released`], arrives under no lock of the
///   store but still inside that turn;
/// - the overload switch asks the host's `leads` inside its turn
///   ([`Self::state_overload_switch`]).
///
/// The registry numbers its own objects, so an object's id is not its row's;
/// the holder keeps the two together ([`Self::standing`], [`Self::object`]).
/// An object's entry is written before the registry tells of the object, at
/// a build and at a replacement, so a reader the registry's event woke finds
/// it. A reader on a hot path reads it there once and keeps it.
pub struct Objects<G> {
    registry: Arc<WorkerRegistry<G>>,
    /// What makes an object's engine connection, where the host handed one.
    connector: Option<Arc<dyn EngineConnector>>,
    /// The credential for workers the host's own discovery finds, if
    /// handed ([`Self::with_found_credential`]).
    found: Option<String>,
    /// The HTTP clients for workers the host's own discovery finds, if
    /// handed ([`Self::with_found_http_clients`]).
    found_clients: Option<Arc<WorkerHttpClientCache>>,
    /// The host's own HTTP clients for rows that dial over HTTP, if handed
    /// ([`Self::with_http_clients`]).
    http_clients: Option<Arc<WorkerHttpClientCache>>,
    /// The host's breaker settings for every object, if handed
    /// ([`Self::with_circuit_breaker`]).
    breaker: Option<CircuitBreakerConfig>,
    /// Whether the object of a host-local row is built with its checks off.
    host_local_unchecked: bool,
    /// This host's gateway id at the controller it follows
    /// ([`Self::follow_as`]). Zero, which names no controller's gateway,
    /// until a watcher tells one.
    own_gateway: AtomicU64,
    /// The host's own model aliases, alias to model, if handed
    /// ([`Self::with_model_aliases`]). A card carries those of its model.
    model_aliases: HashMap<String, String>,
    /// The overload defaults handed, if any
    /// ([`Self::with_overload_thresholds`]).
    overload_defaults: Option<OverloadThresholds>,
    /// Whether those defaults apply ([`Self::state_overload_switch`]). On
    /// until a host says otherwise. Written under the holder's turn, so
    /// every build reads one value.
    defaults_on: AtomicBool,
    /// Whether a lent list states the holder's own runtime number for a row
    /// that states none ([`Self::numbering_wires`]): a controller's holder
    /// alone.
    #[cfg(feature = "in-process")]
    numbers_wires: bool,
    /// The holder's turn: one runs at a time. Held through a write of the
    /// holder's own ([`mod@write`]), a standby's event, a cut laid whole, a
    /// door's read, a first copy and the overload switch. Its place in the
    /// lock order: [`Objects`].
    turn: Mutex<()>,
    /// The entries, behind their lock in the order on [`Objects`]; the
    /// store asks one entry under a turn of the leases' files
    /// ([`Self::lists_rank`], [`Self::count_of`]).
    held: RwLock<Held>,
    /// How many of the holder's writes are between the store taking a row
    /// out and the end of that row's object ([`Self::leaving`]). Stepped
    /// under the holder's turn.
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
    /// For a host whose own load monitor judges overload: the worker
    /// crate's monitor judges an object by the thresholds it states, at
    /// each load report of its worker. Without this an object built from a
    /// row states no threshold, and nothing judges such a worker.
    ///
    /// A row takes its own thresholds alone:
    /// - where it states the external runtime, at every build. A gateway
    ///   registers an external worker with none too, but its update of a
    ///   worker's properties rebuilds it with the defaults; this holder
    ///   does not.
    /// - where it is an engine's row and the host's spec switches overload
    ///   off ([`Self::state_overload_switch`]).
    ///
    /// The worker crate's two defaults are not read: `defaults` stands in
    /// their place, and a signal `defaults` lacks is not judged on a row
    /// that names none. No spec names a threshold.
    #[must_use]
    pub fn with_overload_thresholds(mut self, defaults: OverloadThresholds) -> Self {
        self.overload_defaults = Some(defaults);
        self
    }

    /// Build each object's cards with the host's own model aliases:
    /// `aliases` maps an alias to its model, and a card carries each alias
    /// of its model, as a registration on this host adds one, so the
    /// registry answers a lookup under the alias with the model's workers.
    /// An alias of a model no row names reaches no card. Without it a card
    /// carries no alias.
    ///
    /// For a host that follows a controller's worker list and names models
    /// itself; no row states an alias. Handed once, for the holder's life.
    #[must_use]
    pub fn with_model_aliases(mut self, aliases: HashMap<String, String>) -> Self {
        self.model_aliases = aliases;
        self
    }

    /// For a controller's holder: a lent list's ([`Self::lent`]) worker
    /// whose row states no runtime states the controller's own number for
    /// the row's runtime over its transport ([`wire_number`]), the number
    /// the controller tells with the row. So a request is held to one
    /// runtime and transport also over rows whose registrant numbered none
    /// (a control call's or a provider's). A row whose registration stated
    /// a runtime keeps it.
    ///
    /// Without it a worker states only what its registration stated. An
    /// engine in a host's own process, and a following host's own engine,
    /// read a row with no runtime as meeting no runtime demand.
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

    /// Tell the holder its host's gateway id, `own`, at the controller it
    /// follows. From then on a row that names another gateway as the one
    /// that dials it is put as an entry alone ([`Self::put_beside`]), so
    /// the host's registry and lists get no worker it cannot dial. A row
    /// every gateway reaches, or one that names `own`, still gets an object.
    ///
    /// A watcher calls it before each stream it opens on a link, with the
    /// subject the link's welcome echoes. A holder never told (a gateway
    /// with no controller, a controller's own holder, a host watching on a
    /// bare client) puts an object for every row. An entry stays as put
    /// until its row is put again: a host's gateway is fixed for its
    /// process's life.
    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host's watcher tells it")
    )]
    pub(crate) fn follow_as(&self, own: GatewayId) {
        self.own_gateway.store(own.0, Release);
    }

    /// Whether this host dials a row that states `from`: every row until a
    /// watcher tells a gateway, then a row every gateway reaches or one
    /// that names that gateway.
    fn dials_row(&self, from: Reachability) -> bool {
        match (from, self.own_gateway.load(Acquire)) {
            (Reachability::Any, _) => true,
            (Reachability::Gateway(only), own) => own == GatewayId::LOCAL.0 || own == only.0,
        }
    }

    /// Whether one of the holder's writes is between the store taking a
    /// row out and the end of that row's object: a removal, a key's next
    /// life, or a cut laid whole. Meanwhile the row's worker is no member
    /// of the store, and a lent list still holds it as its object states it.
    ///
    /// Counted before the store's write; counted out after the object's
    /// end, or where the store refused the write. A write whose second step
    /// did not return stays counted: the answer is yes from then on.
    ///
    /// Read after a load of the store's world, a yes says nothing of that
    /// world. A no says, of every row a holder's write had taken out of
    /// that world, that its object's end has returned: the count drops
    /// after that end, and this read takes it with it.
    ///
    /// A host that places its controller's answer asks it too: during a
    /// key's next life the registry lists the old life's object under the
    /// next life's entry, and a target is not placed on it.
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

    /// Hand `credential` to the object of each row the host's own
    /// discovery made ([`DISCOVERY`]), at its build: the one key such a
    /// host calls every worker it finds with. It is the host's own, read at
    /// its start; no row, log or watch holds it. So a replica that did not
    /// register a found row (a standby applying its leader's rows, the
    /// replica that takes the lead after it) still builds its object with
    /// the key, where it was started with the same one. A row of any other
    /// maker takes none.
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
    /// ([`DISCOVERY`]) its HTTP client from `clients`, at its build: one
    /// that presents the host's client identity and trusts its private CAs.
    /// They are the host's own, read at its start, for the reason
    /// [`Self::with_found_credential`] gives, where the replica was started
    /// with the same files.
    ///
    /// A row of any other maker takes none of them: it takes the host's own
    /// where handed ([`Self::with_http_clients`], as the stock controller
    /// does), else the worker crate's own client.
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
    /// `clients`, the host's own cache, at its build, so a worker of
    /// another's list is dialed with the host's request timeout, pooled
    /// idle timeout and private CAs, as one the host registers is. A row
    /// states no pool: its client is the cache's for the default pool. On a
    /// clear-text URL it speaks HTTP/2 by prior knowledge where the row
    /// states its worker answered it ([`WorkerFacts::http_version`]) and
    /// the cache is built for HTTP/2 upstreams, and HTTP/1.1 else.
    ///
    /// Where the cache holds a client certificate, every such worker is
    /// presented it: a host that follows a list it did not write builds
    /// this cache with none.
    ///
    /// A gRPC row and a host-local row keep the worker crate's own client,
    /// unbuilt. A row the host's own discovery made keeps its found client
    /// where found clients were handed too. Where the cache builds no
    /// client, one warning a process says so, and each object keeps the
    /// worker crate's own.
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

    /// Build each object with `settings`, the host's own breaker settings,
    /// so a worker of another's list is held back and tried again where
    /// one the host registers is. A row states no breaker settings, so
    /// every object takes these.
    ///
    /// Without them objects take the worker crate's default (the stock
    /// controller hands none): five failures in a row, each within 60
    /// seconds of the one before, open a breaker for 30 seconds, and two
    /// successes in a row close it.
    ///
    /// An object laid in a standing object's place is built with the same
    /// settings, so it keeps that object's breaker: its failure count and
    /// its open window.
    #[must_use]
    pub fn with_circuit_breaker(mut self, settings: CircuitBreakerConfig) -> Self {
        self.breaker = Some(settings);
        self
    }

    /// Hand the holder the KV tables its rows' lanes are made in. A row is
    /// stated to them where its facts are stated, and its lane retired
    /// where it leaves, so a lane exists exactly while a rank's batch can
    /// be routed to its row. The host's cache-event feed reads the tables
    /// here ([`Self::kv_tables`]), so they are stated once. Without them no
    /// lane is made, which suits a host that indexes no cache event.
    #[must_use]
    pub fn with_kv_tables(mut self, tables: Arc<KvTables>) -> Self {
        self.held.get_mut().tables = Some(tables);
        self
    }

    /// The KV tables handed ([`Self::with_kv_tables`]), if any.
    pub fn kv_tables(&self) -> Option<Arc<KvTables>> {
        self.held.read().tables.clone()
    }

    /// Hand the holder the host's trees of sent prompts. The holder
    /// notifies them, by address, of each row whose object ends, so a tree
    /// names no removed worker past its next pass, and of a next life laid
    /// in its object's place as [`Held::tell_a_list_left`] decides. Without
    /// trees nothing is notified, which suits a host that lends its engine
    /// no tree.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn with_sent_trees(mut self, trees: Arc<SentTrees>) -> Self {
        self.held.get_mut().sent = Some(trees);
        self
    }

    /// The trees handed ([`Self::with_sent_trees`]), if any.
    #[cfg(feature = "controller")]
    pub(crate) fn sent_trees(&self) -> Option<Arc<SentTrees>> {
        self.held.read().sent.clone()
    }

    /// State the overload switch of the host's spec in force: whether the
    /// defaults of [`Self::with_overload_thresholds`] apply, which says the
    /// rows they reach. A holder handed no defaults records the switch and
    /// lays nothing; the same value again lays nothing.
    ///
    /// Where the switch moved, each row it changes (an engine's row that
    /// names none for a signal the defaults state) is laid again, built
    /// anew from the row as the holder holds it, read back off its standing
    /// object, in that object's place: under its id, with its running state
    /// and its KV transfer engine state. A row that names both of its own,
    /// and an external row, keep their objects. An object laid again loses
    /// its overload verdict, the verdict of its row's own threshold too,
    /// until its worker's next load report: the registry's replacement
    /// releases it.
    ///
    /// The call holds the holder's turn from the switch to the last lay, so
    /// every build reads one value. It reads no row of `store`: a row the
    /// holder has not read yet, and another life of a row under its id, are
    /// built under the switch where a cut laid whole lays them. So a host
    /// that states the switch before its first write builds each object
    /// once. A host calls it where its spec takes force; a controller's
    /// document door does, after each generation's entry and inside the
    /// door's lock.
    ///
    /// After each lay the call settles the status the object took from its
    /// standing object with the table's, as a write call does after a put
    /// that replaces ([`Self::upsert`]). `leads` is the host's own word of
    /// its lead, asked inside the holder's turn, under the object's lock and
    /// again under the store's. It must call nothing that takes the turn,
    /// that object's lock or the store's lock: none of the holder's read,
    /// write or status calls. Where it holds, the table is told the object's
    /// status; where not, the table is not written and the object takes the
    /// status its row holds.
    ///
    /// Returns how many objects were laid again.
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

    /// Whether this host dials `worker`, as a host's load monitor asks
    /// ([`load_monitor`](super::load_monitor)). No only for the object of a
    /// row that one gateway alone reaches, where the host asked for such
    /// objects with their checks off ([`Self::with_host_local_unchecked`]);
    /// yes for every other worker, one with no object of the holder's too.
    ///
    /// The answer is the row's reach as the object's entry holds it. A row
    /// that states another reach is laid again with a new object, so the
    /// answer holds for an object's life.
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
    /// object and its remainder under one hold of the entry: the row it
    /// was laid from, with the object's own status. No row table is read.
    /// `None` as [`Self::standing`] answers it.
    pub(crate) fn row_of(&self, object: &ObjectId) -> Option<WorkerRow> {
        let held = self.held.read();
        held.rows
            .get(object)
            .map(|laid| laid.remainder.row(laid.object.as_ref()))
    }

    /// [`Self::row_of`] with the models that row stated
    /// ([`RowRemainder::row_before`]): the row before a write, as the
    /// holder hands it to the store. The write decides over
    /// [`Self::row_of`]. `None` as [`Self::row_of`] answers it.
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

    /// What the worker `list` lends under row id `id` says of its row
    /// ([`RowLent`]): what a pair's lease keeps of its prefill's row, read
    /// off the object a decision's own generation lends. `place` is where
    /// the caller expects that worker in the list; the list's facts are
    /// walked only where that place states none or another worker's. Then
    /// one read of the entry under its read lock.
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

    /// The row the holder holds this very `object` for, found by its
    /// address: one read of the entry, one lookup. `None` for an object
    /// with no entry, or one another object was laid in the place of: a
    /// key's next life stands under the same URL with a row of its own, and
    /// an old-life object finds none. A host that placed a request on the
    /// object reads its controller's row of the worker by it.
    ///
    /// The answer is the holder's alone, where [`Self::standing_of`] is
    /// asked after a read of the registry. During a write's two steps they
    /// differ: an object the registry let go answers its row here until the
    /// holder's own entry leaves.
    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host under a controller reads it")
    )]
    pub(crate) fn row_standing(&self, object: &Arc<dyn Worker>) -> Option<WorkerId> {
        self.held.read().by_object.get(&place_of(object)).copied()
    }

    /// The reach row `row` states, as its entry holds it: its worker's
    /// wires and who dials it. `None` for a row with no entry. An entry
    /// that stands alone answers too, though no list holds its worker. A
    /// host under a controller reads by it what its controller takes of a
    /// worker for that host.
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

    /// The number this host's controller reads the workers of `list` that
    /// a request is held to by: those the host states the runtime `held` of
    /// ([`FixedFacts::demands`]), a number of the host's own. A controller
    /// reads a row by the runtime its registration stated or, where it
    /// stated none, by the number it told of the row's runtime over its
    /// transport ([`WorkerFacts::wire_number`]).
    ///
    /// - [`HeldRows::AsStated`] where the list carries no facts: the host
    ///   states nothing of its workers, and its frame states the demand as
    ///   the request does.
    /// - [`HeldRows::Number`] where the rows of all those workers are read
    ///   by one number, and that number names no other worker of the list.
    /// - [`HeldRows::NoNumber`] where the list carries facts and:
    ///   - none of its workers states `held`: an answer names a worker of
    ///     the list, and the host holds the request to none of them;
    ///   - a held worker stands for no row here, a held row states no
    ///     runtime and was told no number, or two are read by two numbers:
    ///     a controller would hold the request to some of them, or none;
    ///   - a registration stated the number and a worker the request is not
    ///     held to is read by it: the controller could answer that worker,
    ///     and its host would pass the answer over.
    ///
    /// A told number names the held workers alone with nothing more read: a
    /// controller makes it of the row's runtime and transport, and the host
    /// holds the request to one runtime and transport. A number a
    /// registration stated is its party's own, so only then are the list's
    /// other workers read for it.
    ///
    /// One read of the entries under their read lock: two lookups for each
    /// held worker, and none for any other where the number was told.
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
    /// `row` itself for rank 0, else the row that dials the same address at
    /// that rank. `None` where the holder laid no such row, holds no object
    /// for `row`, or `row` is above rank 0 by the facts it was laid from.
    /// Only an engine's rank 0 row holds its one events stream, whose
    /// writer routes a rank's batch by this answer, so a row laid again
    /// above rank 0 routes none. One lookup by row id; a rank above 0 also
    /// reads the engine's ranks by the address the row's object dials.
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

    /// The rows of every rank of the engine whose rank 0 row is `row`, its
    /// own included: the rows that dial the address `row`'s object dials.
    /// Empty where the holder holds no object for `row`, or `row` is above
    /// rank 0 by the facts it was laid from: such a row's stream is routed
    /// no rank ([`Self::rank_row`]). One read of the entry.
    pub(crate) fn rank_rows(&self, row: WorkerId) -> Vec<WorkerId> {
        let held = self.held.read();
        let lowest = held.objects.get(&row);
        let lowest = lowest.filter(|(_, laid)| laid.remainder.dp_rank == 0);
        let ranks = lowest.and_then(|(_, laid)| held.ranks.get(engine_of(laid.object.as_ref())));
        let ranks = ranks.into_iter().flatten();
        ranks.map(|&(_, ranked)| ranked).collect()
    }

    /// Whether row `row` is at rank `rank` by the facts its object was laid
    /// from; `false` for a row the holder holds no object for. Asked of the
    /// worker a dispatch report names, which may have left or changed rank
    /// since its decision. One lookup under the entry's read lock, a leaf:
    /// the caller may hold a turn of the leases' files.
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

    /// The object that stands for row `row`, owned; `None` for a row the
    /// holder holds no object for. Asked of the worker a request's end
    /// names (which may have left since its decision) or a controller's
    /// answer names, and by a lay in the standing object's place. One lookup
    /// under the entry's read lock, a leaf: the caller may hold a turn of
    /// the leases' files. The lock is let go before the answer returns, so
    /// nothing is asked of the object under it.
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

    /// The ids of the rows a cut of `rows` drops: each row that holds an
    /// object and that the cut does not name. The one list of a cut's
    /// dropped rows: the store's entry is handed their rows by it, and
    /// [`Self::reconcile`] ends their objects by it.
    fn dropped_by(&self, rows: &[WorkerRow]) -> Vec<WorkerId> {
        let stand: HashSet<WorkerId> = rows.iter().map(|row| row.id).collect();
        let held = self.held.read();
        let gone = held.objects.keys().filter(|id| !stand.contains(id));
        gone.copied().collect()
    }

    /// Lay a cut's rows whole. The objects of rows that went (`gone`, by
    /// [`Self::dropped_by`]) whose URL no row of the cut takes are dropped
    /// first; then every row its object does not state as it stands is laid
    /// again. No held revision is trusted alone: in another history a row
    /// under a held id and revision may be another life with other facts,
    /// so the facts read back off the object are compared too. A row that
    /// stands so may still be another life, made by another or admitted at
    /// another time: its object stays, and its entry is stated again
    /// ([`Self::remade`]).
    ///
    /// A row that went whose URL a row of the cut takes is not dropped
    /// first: it leaves at that row's put, after the build of the object
    /// laid in its place ([`Self::put_beside`]). So a cut that names every
    /// address under another id leaves a model of two workers or more one
    /// of them at every registry write. One that no put ended is dropped
    /// after the lays: no object outlives the cut that dropped its row.
    ///
    /// `old` says what that put does with the row that went ([`OldLife`]).
    /// Under a watcher's snapshot its object stays until the registry's
    /// write lays the new row's in its place, with its running state: a
    /// request in flight at the address still counts on the standing
    /// object, and the registry removes nothing. A row this host does not
    /// dial stands alone, and the object leaves.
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

    /// Whether `row`'s object states the row as it is now: its revision,
    /// and its facts read back off the object. Such a row keeps its object
    /// and place. Models set on the object since its build read back as
    /// set, so a row that states others does not stand.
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
    /// where the row is still at that revision
    /// ([`MemoryStore::told_status`]); no row is copied. Read under the
    /// object's mutation lock, so of two such reads the later one's status
    /// stays on the object.
    fn table_status(store: &MemoryStore, standing: RowRevision) -> Option<ObjectStatus> {
        store
            .told_status(standing.row, standing.revision)
            .map(status)
    }

    /// Copy the row's told status onto its object under the lock the
    /// health adapter writes under, where the object's entry still names
    /// that row at its current revision. The registry writes the status and
    /// tells it. Dated as a move ([`Since::follow`]).
    fn copy_status(&self, store: &MemoryStore, row: WorkerId) {
        self.copy_status_dated(store, row, Since::follow);
    }

    /// [`Self::copy_status`], with how the status is dated after the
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
    /// ([`Self::put_alone`]): the registry holds no object under `id`. The
    /// entry's object is the row's record, and a status written on it would
    /// publish its worker's series. So where the table's status differs,
    /// the entry takes an object built again from its row in that status.
    /// Nothing is registered or told.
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

    /// Date the status of the object under `id` after a status write of the
    /// holder: under the object's mutation lock, with the status it holds
    /// there. The instant is read after the move, so a date never precedes
    /// its status. The registry is told no status and sends no event.
    ///
    /// `dating` is [`Since::follow`] after every write but a cut's: where
    /// the recorded status already matches, the old time stays, so a write
    /// that left the status as it stood, or a move taken back, dates
    /// nothing. After a cut laid whole it is [`Since::anew`]: the status
    /// counts from the lay.
    ///
    /// Every status the holder writes or tells passes [`Self::status_under`]
    /// or [`Self::copy_status`], and each dates it here. A status another
    /// writer moves is dated at the holder's next write of that object:
    /// until then the record names another status, and a reader is told no
    /// time.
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

    /// Drop the object held for row `id`, if any. An entry that stands
    /// alone ([`Self::put_beside`]) leaves with the id the registry
    /// reserved for its URL: no worker ever stood under it.
    ///
    /// Only a reservation that names the entry's own id is released. Where
    /// another writer took the entry's object out, the registry forgot its
    /// URL's id with it; the id the URL names then is one a put reserved
    /// before this end, for that put's object.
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

    /// Lay `row`'s object, built from the row. `old` is what the put does
    /// with an object another row holds under the URL.
    ///
    /// A watcher's snapshot hands on at every row it lays, so each that
    /// reads pending as built is admitted anew ([`OldLife::HandsOnAnew`]),
    /// a row laid again under its own id too (a cut trusts no held id,
    /// [`Self::reconcile`]). A drain's mark on the row's own object
    /// survives that write, as the registry's admission anew leaves it:
    /// the replacement reads draining, and the status the cut tells follows
    /// it. One on another row's object is cleared, as at every hand-on
    /// ([`Self::put_beside`]). A told change in place keeps its counts, and
    /// a restore's lay ends the standing object first.
    fn lay(&self, row: &WorkerRow, old: OldLife) {
        self.put(row, self.build(row), old);
    }

    /// State the entry of `row`'s standing object again from the row: its
    /// maker and admission time. The caller found the row's facts and
    /// revision to be the ones its object states ([`Self::stands`]), so
    /// nothing a generation's lists, pair classes or encode columns come
    /// from moves, and the registry is not written. The object and its
    /// count stay. An entry that stands alone states no rank and takes no
    /// lane here either ([`Self::put_alone`]).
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

    /// Build `row`'s object for a lay that writes no row, where `row` was
    /// read back off the holder's object for it. The object is built of its
    /// standing object's labels and shares that object's KV transfer engine
    /// state, the id in force and the mark of an unfinished re-read, as a
    /// worker's metadata update does ([`BasicWorker::share_kv_engine_state`]).
    ///
    /// The row read back states the id in force among its labels. Built of
    /// those, the object would hold a re-read id as the one it was built
    /// with, so the tell after the next passing probe would find nothing to
    /// write ([`Self::tell_engine_id`]), and the table, the journal and
    /// every follower would keep the old id. Built of the standing object's
    /// labels, the tell stays owed. With the state shared, a re-read still
    /// owed is made at the next probe, and an id a probe of the standing
    /// object reads after the lay reaches its replacement.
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

    /// Build `row`'s object for a write that changes the row in place: it
    /// takes the place of the holder's object for the row, and keeps that
    /// object's KV transfer engine state. An unfinished re-read's mark
    /// crosses the write: the re-read is owed to the engine, whatever the
    /// row states.
    ///
    /// - Where the row states the id in force on the standing object (or
    ///   neither holds one), the new object shares that object's state, as
    ///   [`Self::build_again`] does: an id a probe of the standing object
    ///   reads after the lay reaches the new one, and the tell after the
    ///   next passing probe writes the row with it. A patch states that id,
    ///   read back off the object, and so does a registration silent of it
    ///   at a door.
    /// - Else the writer's choice holds: the object holds the row's id in a
    ///   state of its own, with the mark as it is at the lay. It is marked
    ///   too where the standing object holds an id no row states
    ///   ([`untold_engine_id`]): that id leaves with the object, and no tell
    ///   would write it. A marked object's next passing probe reads the
    ///   engine again, and the tell writes what that read finds.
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
        // The row's own thresholds over the host's defaults, which an
        // external row, and every row while the switch is off, never takes.
        if let Some(defaults) = self.overload_defaults {
            worker = worker.overload(thresholds(&row.facts.overload));
            if !external(&row.facts.engine_kind) && self.defaults_on.load(Relaxed) {
                worker = worker.overload_defaults(defaults);
            }
        }
        // The host's breaker settings, if handed: a row states none.
        if let Some(settings) = &self.breaker {
            worker = worker.circuit_breaker_config(settings.clone());
        }
        // The registry's signal sender: the object says its connect signal
        // and each move of its liveness veto to the collector's loop.
        let mut worker = worker.connect_signal_tx(self.registry.connect_signal_sender());
        if let Some(connector) = &self.connector {
            worker = worker.engine_connector(Arc::clone(connector));
        }
        // The found credential, only for a row the host's own discovery
        // made.
        let found = matches!(&row.maker, Registrant::Provider(by) if by.provider() == DISCOVERY);
        if let Some(credential) = self.found.as_ref().filter(|_| found) {
            worker = worker.api_key(credential.clone());
        }
        // The one cache the HTTP client comes from, as the two HTTP client
        // builders say. A cache built for HTTP/2 upstreams dials by the
        // version the row says its worker answered: the host's switch stands
        // over the row's.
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

    /// Put `object` in the registry as `row`'s: under a new id where the
    /// row's URL holds no object, else in the place of the one that stands
    /// there, under its id and with its running state. An object another
    /// row holds under the URL goes by `old` ([`OldLife`]): under a key's
    /// next life and a watcher's snapshot the object takes its place too,
    /// under the id the registry gave the address; under every other write
    /// it is dropped first. Where the registry holds nothing under the URL
    /// by then, the object is registered under a new id. A row holds one
    /// object: where its own object stands under another URL, that one is
    /// dropped first too. A cut that names an id again under another address
    /// lays its rows in order: the first's object ends, and the last stands
    /// until a later row of the cut takes its address.
    ///
    /// Whether a next life starts pending is read off the object as built;
    /// one that does is admitted anew ([`OldLife::HandsOnAnew`]). No probe
    /// of the old life lands between: the two are one write, and from it on
    /// such a probe's outcome is stale. The store's rule starts another
    /// worker's next life pending, and one behind a drain. The same worker's
    /// next life starts in the status that stood: where that is not pending
    /// it is laid as it was handed, and its counts stand, as under a row
    /// changed in place. The writer lays the status the row tells behind
    /// this put once more ([`Self::copy_status`]), as the store's word. The
    /// store's table is told nothing here: it holds the next life's row
    /// already.
    ///
    /// A row its host does not dial is put as its entry alone, and the
    /// registry is written nothing ([`Self::put_alone`]). The entry's count
    /// handle follows [`Laid::count`].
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
        // A key's next life finds its old life's object under the URL: it
        // ends first, or only its entry leaves where it hands its running
        // state on, and the trees learn what `tell_a_list_left` decides.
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
        // The status time: the standing object's where this one replaces
        // it, else a new one from the status the object was built in.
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
        // laid over. Where none hands on it stays, on the row's own object
        // and on one with no entry. A row its controller tells draining
        // keeps the shared status, so no status is told of it. A next life
        // admitted anew is registered as another worker: the registry
        // counts its probes anew, and lays pending under its replacement's
        // lock unless such a mark stands.
        let told_draining = object.status() == ObjectStatus::Draining;
        let clear_drain = handed.is_some() && !told_draining;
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
    /// alone. No object is registered, so no list of the host holds the
    /// worker and no registry event tells it.
    ///
    /// What stands for the row leaves first, its registry object with it,
    /// so a row that turned away from this host leaves the host's lists
    /// here. An object another writer left under the URL leaves too, as a
    /// lay would take its place: the row states who dials the address.
    ///
    /// The entry then stands under the id the registry reserves for the
    /// row's URL, with `object` as the row's record. The row before a later
    /// change is read back from it, as from every entry, so the store takes
    /// that change. A row that turns to this host is put in the entry's
    /// place, and its object registered under that id.
    ///
    /// The entry states no rank and takes no KV lane ([`Held::state`]): its
    /// engine sends this host no batch. Its object is never dialed, bound
    /// or probed: a build starts none of the three, and what does (a route,
    /// a health loop, a load monitor) finds its workers in the registry.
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
    /// `laid` states none. The registry releases a verdict before its swap
    /// and outside its overload writers' lock, so a report landing between
    /// the two sets the flag again on the running state both share; on an
    /// object no report judges, it would stay until its worker left.
    ///
    /// The race: after the swap the registry drops a write through
    /// `standing`, but a writer may still hold the lock from before the
    /// swap, its write not made yet. So a write through `standing` goes
    /// first, of the value the flag does not hold, so that the call takes
    /// the lock ([`WorkerRegistry::set_worker_overloaded`] returns before it
    /// where the flag already holds the value): the registry drops it after
    /// that writer. Either way the release that follows is the last write
    /// on the flag.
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

/// A removal of row `id` in two steps: `told`, the store's write of it,
/// then `behind`, what the removal does after the store's yes. Answers
/// what `told` answers; `behind` runs where it answers yes.
///
/// Where a step unwinds, the store is asked for the row, and where it no
/// longer holds it `behind` runs (a second time where it had begun). A
/// fault of that read or run stops there ([`contained`]): its payload is
/// released in the holder's turn, and what the run had not done stays
/// undone. Once that release returns, the caught unwinding is resumed. The
/// read takes the store's membership lock and lets it go; `behind` runs as
/// after a yes: in the holder's turn, under no lock of the two steps, whose
/// frames have unwound.
///
/// Counted in `leaving` before `told` ([`Objects::leaving`]); counted out
/// where `behind` returned and where the row stands (`told` answered no, or
/// the store holds the row after an unwinding). A removal whose `behind`
/// did not return stays counted.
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
    /// the cell beside them and what the holder's rows say of each
    /// ([`FixedFacts`]): for a host that decides over the registry's worker
    /// lists. A single request's list is the workers of [`Role::Single`]
    /// alone. A host takes a model's generation from the registry
    /// ([`WorkerRegistry::model_generation`]).
    ///
    /// A generation's lists are cut once, at its first ask, by one pass over
    /// its members and one read of the holder's rows, whoever published it:
    /// the holder's own write, or another writer of the registry. Asks that
    /// meet there wait for that one pass; every later ask is one read. A
    /// generation keeps what its first ask read for as long as it stands,
    /// and a membership change publishes another.
    ///
    /// A fact a generation carries (these lists' image bit and demand facts,
    /// and what [`Self::pair_classes`], [`Self::encode_columns`] and the
    /// reach are derived from) can move within a row's life. A write that
    /// moves one gets the row a new object, in place or as another life,
    /// which publishes a generation whose first ask reads it as written. So
    /// the first decision after the write's answer reads it, and the store
    /// publishes nothing for the write. A raw store write that moves one
    /// publishes where a cut laid whole lays the row again.
    ///
    /// A member the holder holds no row's object for is left out of the
    /// lists and counted ([`Self::unstated`]). So every lent worker states
    /// its row's id, and a decision's target names a worker by that id and
    /// its place in the lent list, not among the generation's members.
    ///
    /// The first ask reads each member's registry id, then the holder's
    /// entry once, under its read lock and with no other lock taken under
    /// it. The holder asks no list and calls nothing of the engine while it
    /// writes its entry. So an ask and a membership change can wait on each
    /// other for the entry's lock, never in a cycle.
    #[must_use]
    pub fn lent<'a>(&self, generation: &'a Members, role: Role) -> LentList<'a> {
        generation.lent(role, |members| self.fixed_facts(members))
    }

    /// Who can dial each worker of the list [`Self::lent`] lends for
    /// `role`: the wires its row states and the gateways that dial it, at
    /// the worker's place in that list. A host that decides for one gateway
    /// reads it for the places that gateway may take.
    ///
    /// Cut with the lists, by the same pass ([`Self::lent`]): it holds as
    /// many workers as the lent list, in its order, and a decision that
    /// takes both of one generation reads them as one pass saw them.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn reach<'a>(&self, generation: &'a Members, role: Role) -> &'a ListReach {
        generation.reach(role, |members| self.fixed_facts(members))
    }

    /// The hash ring over `generation`'s workers, as a gateway lays its own
    /// over a model's workers ([`MembersRing`]): the workers of the lists
    /// [`Self::lent`] lends, each once, named by the id its row states. A
    /// host that decides for gateways lends it to the decision of a request
    /// whose gateway states its place on that ring.
    ///
    /// Laid once, at the generation's first ask of it, after its lists are
    /// cut ([`Self::lent`]): a generation none of whose requests states a
    /// place lays none.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn ring<'a>(&self, generation: &'a Members) -> &'a MembersRing {
        generation.ring(|members| self.fixed_facts(members))
    }

    /// How many of the holder's rows name an engine family, and how many a
    /// zone, that `lists` do not hold: `engines`, then `zones`. A family is
    /// a row's runtime name as the holder reads it ([`runtime`]), so the
    /// spellings it knows of one runtime are one family. Lists that name no
    /// family and no zone leave no row outside them, and no row is read.
    ///
    /// Counted at a scrape, with no turn and no store lock taken. The
    /// holder's read lock is held only to take each row's remainder
    /// ([`Self::every_remainder`]); the names are read after it.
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

    /// Every row's remainder, taken under the holder's read lock: one count
    /// a row, and no name read there. A writer of a row waits for it, and
    /// so does a decision's read that comes after that writer: the lock
    /// lets no reader pass a waiting writer.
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

    /// What `row` states for a request's hard demands, as a lent list
    /// carries it. A controller's holder states its own number for the
    /// runtime of a row that states none ([`Self::numbering_wires`]).
    fn demands_of(&self, row: &RowRemainder) -> DemandFacts {
        let mut demands = row.demand_facts;
        if self.numbers_wires && demands.runtime == 0 {
            demands.runtime = wire_number(&row.engine_kind, row.wire_modes);
        }
        demands
    }

    /// What the holder's rows say of each of `members`, in order: whether
    /// the worker takes images, its row's id, what it states for a
    /// request's hard demands, and who can dial it. `None`, counted, for a
    /// member the holder holds no row's object for.
    /// - Images: its row's word, but a decode of a runtime that a gateway's
    ///   own encode stage holds to no such word is lent as taking images
    ///   ([`lends_images`]).
    /// - A realtime session: asked of its object by the worker crate's own
    ///   test, since no row states that fact beside its labels.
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
                    // As the row states (`demands_of`), but realtime, which
                    // no registration's block states, is the object's own.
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
    /// The classes are the store's pairing rule and no other
    /// ([`PairClasses::derive`]), over each lent worker's row: its wires, its
    /// engine kind and its pairing descriptor, or, for a row that states no
    /// descriptor, what its worker object offers a partner
    /// ([`pairing_descriptor`](super::pairing_descriptor)). The
    /// prepared-input contract is read of the worker object alone: where the
    /// object states none the worker has none, whatever its row's descriptor
    /// states. A lent worker whose row's object was replaced or ended before
    /// a set is derived pairs with nobody in that set: class `0`.
    ///
    /// A generation keeps one set a pairing mode, derived at the first ask
    /// under the mode from the rows' wires, engine kind, labels and
    /// descriptor, and kept as [`Self::lent`] keeps the lists. The first ask
    /// runs the rule with the entry's read lock let go; its work grows with
    /// the two lists and the pairs of offers that differ among them. Every
    /// later ask under the mode is one read and takes no lock, and a
    /// decision under way keeps the set it read.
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
    /// ([`EncodeClasses::derive`]), over one member for each lent worker in
    /// its list's order, made of its row's engine kind and its end of the
    /// encode handoff. A lent worker whose row's object was replaced or
    /// ended before the columns are derived states no end there: an encoder
    /// of class `0`, which takes no item, and a prefill no encoder hands
    /// to. Where no prefill is lent, an encoder keeps the class of its end,
    /// and the pair's own decision answers for the missing side.
    ///
    /// A generation keeps one pair of columns, derived from the rows' engine
    /// kind and encode offer and kept as its pair classes are
    /// ([`Self::pair_classes`]).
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
    /// place, where the row's object still stands for the worker: one read
    /// of the holder's entry, let go before a rule runs over it.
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
