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
#[cfg(feature = "in-process")]
use smg_worker::{labels, worker::WorkerType};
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
        demands::RouteSupport, DemandFacts, EncodeClasses, EncodeMember, FixedFacts, LentList,
        PartnerClasses, Role,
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

/// The models whose last ring the holder keeps ([`Objects::ring`]). A ring
/// holds 150 points a worker, 16 bytes each: 2.4 megabytes at a thousand
/// workers. A name past these lays its next ring whole.
#[cfg(feature = "in-process")]
const RINGS_KEPT: usize = 8;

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
///
/// An entry laid in another object's place (the holder's, or one left under the URL)
/// answers that object's count until the registry's write returns, then its own
/// ([`Objects::put_beside`]): an earlier lease on its own count would lose its step.
/// Where that write unwinds the standing count stays; where the registry handed no
/// running state on (its warning line), a lease booked between the writes stays on it.
#[derive(Clone)]
struct Laid {
    /// What of the row the object does not hold as stated, with the row's
    /// id and the revision the object was built from.
    remainder: Arc<RowRemainder>,
    object: Arc<dyn Worker>,
    /// The object's own count, which a lease on the row's worker steps
    /// ([`Objects::count_of`]); made once where the object is laid.
    count: Arc<dyn HostCount>,
    /// When the object's status became current here ([`Objects::date_status`]);
    /// one laid in another's place keeps the standing one's.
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
    /// No such number; the cases are on [`Objects::read_by`].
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

/// What a put does with the object that another row holds under the put's URL:
/// the old life of the row's key.
///
/// Where it hands on, the old object stays until the registry's write lays the
/// row's object in its place, with its running state, its status and its probe
/// counts: requests still running on the address keep counting, and its breaker
/// stays. A drain's mark the row does not tell is cleared in that write, with
/// no event.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OldLife {
    /// It ends first, and the row's object gets a new id and running state: a
    /// standby's restore, and every write that is not a key's next life.
    Ends,
    /// It hands on: a key's next life, and a watcher's snapshot (its host
    /// counts a request by a guard on the address, whatever the row's id).
    HandsOn,
    /// [`Self::HandsOn`], and the write admits it anew under the old object's
    /// mutation lock: probes from zero, pending unless a drain marks it.
    HandsOnAnew,
}

/// What stands, by each of its keys.
#[derive(Default)]
struct Held {
    /// A row's object id and [`Laid`], by row id; an entry may stand alone
    /// ([`Objects::put_alone`]). [`Self::replace`] keeps it and `rows` in step.
    objects: FxHashMap<WorkerId, (ObjectId, Laid)>,
    /// An object's row, by the object's id in the registry.
    rows: HashMap<ObjectId, Laid>,
    /// A standing object's row, by its address ([`place_of`]): an entry exists
    /// exactly while the row's entry holds that object.
    by_object: FxHashMap<usize, WorkerId>,
    /// The rows of each engine's ranks, by the address they dial: what
    /// routes a rank's batch on the engine's one events stream.
    ranks: HashMap<String, Vec<(u16, WorkerId)>>,
    /// The KV tables handed, if any ([`Objects::with_kv_tables`]). A row's
    /// lane is made and retired under this lock ([`Objects`], lock order).
    tables: Option<Arc<KvTables>>,
    /// The host's sent-prompt trees, if handed ([`Objects::with_sent_trees`]);
    /// notified under this lock ([`Objects`], lock order).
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

    /// Notify the trees of row `id`'s object's address, as at an end, where
    /// `next`, a key's next life laid in its place, left a list the old life
    /// stands in ([`Self::left_a_list`]) or `stated` moves a fact other than
    /// the models ([`moved_models_alone`]): such a fact decides places, and the
    /// address's entries would hide another worker's shorter match.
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

    /// Whether `next` left a list `old` stands in: its role moved, or the
    /// registry ([`worker_model_ids`]) no longer lists it under a model
    /// `stated` by the old row, or for none under `old`'s own model: the
    /// registration's lists, not the cards `old` serves now. The wildcard's
    /// list ([`UNKNOWN_MODEL_ID`]), decided over every worker, is never left.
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
    /// `laid` under its object's id, or nothing where the row leaves; the row's
    /// and the object's entries share the two pointers. Answers the entry taken
    /// out. The old object's `by_object` entry leaves before the new one's is
    /// written, so a lay that writes one object twice keeps its entry.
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

/// Whether `next` states the worker `old` stated with only its models moved
/// ([`WorkerFacts::alike_but_models`]): any other fact may decide a request's
/// places. The incarnation is not compared, nor a KV transfer engine id label
/// with a value, which a health loop writes on the object as a field; one with
/// no value is a label a selector can name, and is compared.
#[cfg(feature = "controller")]
fn moved_models_alone(old: &WorkerFacts, next: &WorkerFacts) -> bool {
    old.alike_but_models(next, |old, next| {
        let held = |(name, id): &(&String, &String)| *name != KV_ENGINE_ID_LABEL || id.is_empty();
        old.iter().filter(held).eq(next.iter().filter(held))
    })
}

/// A replica's worker objects: for every row of the membership store, one
/// object in the registry and none beside, but for a row another gateway dials
/// once a watcher named the host's own (`follow_as`), whose entry stands alone
/// under the id the registry reserved for its URL. The holder is the registry's
/// one writer: every writer of a row writes through it, and an object another
/// left under a row's URL is replaced.
/// The registry numbers its own objects; the holder maps ids and rows
/// ([`Self::standing`], [`Self::object`]) and writes an entry before the
/// registry tells of its object, so a reader the event woke finds it.
///
/// A row whose facts change gets a new object under the same id; a key's new
/// incarnation, a new object and id; a status change, none. An entry's revision
/// never moves under an object that stands. What a `with_*` builder hands
/// reaches the objects built after it. A change handed to the store around the
/// holder ([`MemoryStore::follow`]; no product code does) takes no turn: no
/// object or copy holds its row until a cut laid whole, or a later event of the
/// row that the store takes, lays it.
///
/// # Invariants
/// - Lock order: a door's turn or a document door's lock, the holder's turn, a
///   turn of the leases' files, an object's mutation lock, the store's membership lock.
/// - No store lock is held over a registry write, and the entries are written
///   only in the turn.
/// - Under the entries' lock only the KV tables' or the sent trees' own lock is
///   taken, each a leaf.
/// - The turn is not reentrant; a store's journal runs in the turn of the write
///   it tells, [`crate::store::Journal::released`] included.
/// - A row's facts are written in the turn, from decision to journal: a first
///   copy cut in a turn states exactly the rows told at its place.
///
/// # A host's write calls
///
/// [`Self::upsert`], [`Self::patch`] and [`Self::remove`] run in the turn, one
/// at a time; [`Self::connect_row`] and [`Self::drain_row`] take no turn,
/// running under the object's mutation lock, so they can run beside a row call
/// or a status call on another object. Each takes the store's lock inside and
/// names no term (a controller's crate-private entries take one). A call whose
/// caller read a row that no longer stands writes nothing; all but
/// `connect_row` say so, and the caller reads again. A host numbers each life
/// of a key itself: a key registered again under an incarnation it had stands
/// under its old id at the first revision, so a call guarded by the earlier
/// life's id and revision lands on it. A host asks whether it leads before it
/// calls, and one that does not lead must not write: the write lands in its
/// own store alone, its leader's next event no longer fits, and the leader's
/// snapshot takes it back.
///
/// # A host's read calls
///
/// [`Self::read_row`], [`Self::read_row_under`] and [`Self::checkpoint`] take
/// the turn. Code run in a turn that calls anything of the holder that takes it
/// (these, [`Self::upsert`], [`Self::patch`], [`Self::remove`]) never returns.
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
    /// This host's gateway id at its controller ([`Self::follow_as`]): zero,
    /// which names no controller's gateway, until a watcher tells one.
    own_gateway: AtomicU64,
    /// The host's own model aliases, alias to model, if handed
    /// ([`Self::with_model_aliases`]). A card carries those of its model.
    model_aliases: HashMap<String, String>,
    /// The overload defaults handed, if any
    /// ([`Self::with_overload_thresholds`]).
    overload_defaults: Option<OverloadThresholds>,
    /// Whether those defaults apply ([`Self::state_overload_switch`]): on until
    /// a host says otherwise. Written in the turn, so every build reads one.
    defaults_on: AtomicBool,
    /// Whether a lent list states the holder's runtime number for a row stating
    /// none ([`Self::numbering_wires`]): a controller's holder alone.
    #[cfg(feature = "in-process")]
    numbers_wires: bool,
    /// The holder's turn: one runs at a time. Its place in the lock order:
    /// [`Objects`].
    turn: Mutex<()>,
    /// The entries, locked as [`Objects`] orders; the store asks one under a
    /// leases' file turn ([`Self::lists_rank`], [`Self::count_of`]).
    held: RwLock<Held>,
    /// How many of the holder's writes are between the store taking a row out
    /// and the end of its object ([`Self::leaving`]). Stepped under the turn.
    leaving: AtomicU32,
    /// How many members of a generation the holder held no row's object
    /// for when it cut the generation's lists ([`Self::unstated`]).
    #[cfg(feature = "in-process")]
    unstated: AtomicU64,
    /// The ring the holder laid last for each of a few models
    /// ([`Self::ring`]), the latest lay first: a model's next generation
    /// lays its ring over the one kept here. A ring names its workers by
    /// address alone, so no worker stays alive by a kept ring. Behind a
    /// lock that is a leaf of the holder's order: it is held for a read or
    /// a write of this list alone, and under it nothing is taken.
    #[cfg(feature = "in-process")]
    rings: Mutex<Vec<(Box<str>, Arc<MembersRing>)>>,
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

    /// Build each object with overload thresholds: the row's own, and
    /// `defaults` for each signal the row names none for. A row whose
    /// thresholds change is laid again. Without this an object built from a row
    /// states no threshold, and the worker crate's monitor judges no such
    /// worker.
    ///
    /// A row takes its own thresholds alone where it states the external
    /// runtime (a gateway's update of a worker's properties rebuilds one with
    /// the defaults; this holder does not), or while the host's spec switches
    /// overload off ([`Self::state_overload_switch`]). The worker crate's two
    /// defaults are not read: a signal `defaults` lacks is not judged on a row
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
            #[cfg(feature = "in-process")]
            rings: Mutex::new(Vec::new()),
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

    /// Whether one of the holder's writes is between the store taking a row out
    /// and the end of that row's object: a removal, a key's next life, or a cut
    /// laid whole. Meanwhile the row's worker is no member of the store, and a
    /// lent list still holds it. Counted out after the object's end or the
    /// store's refusal; a write whose second step did not return stays counted.
    /// Read after a load of the store's world, a no says every row a holder's
    /// write took out of that world has had its object's end return; a yes says
    /// nothing of that world. During a key's next life the registry lists the
    /// old life's object under the next life's entry, so a host placing its
    /// controller's answer asks it too, and places no target there.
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
    /// `clients`, the host's own cache, for the default pool, at its build: a
    /// worker of another's list is dialed with the host's timeouts and private
    /// CAs, as one the host registers is. On a clear-text URL it speaks HTTP/2
    /// by prior knowledge where the row states its worker answered it
    /// ([`WorkerFacts::http_version`]) and the cache is built for HTTP/2
    /// upstreams, and HTTP/1.1 else. Where the cache holds a client
    /// certificate, every such worker is presented it: a host that follows a
    /// list it did not write builds this cache with none. A gRPC or host-local
    /// row keeps the worker crate's own client, and a found row its found
    /// client where handed. Where the cache builds no client, one warning a
    /// process says so, and each object keeps the crate's own.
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

    /// Build each object with `settings`, the host's own breaker settings, so a worker of another's
    /// list is held back and tried again where one the host registers is. A row states no breaker
    /// settings.
    ///
    /// Without them objects take the worker crate's default (the stock controller hands none): ten
    /// failures in a row, each within 120 seconds of the one before, open a breaker for 60 seconds,
    /// and three successes in a row close it.
    ///
    /// An object laid in a standing object's place is built with the same settings, so it keeps
    /// that object's breaker: its failure count and its open window.
    #[must_use]
    pub fn with_circuit_breaker(mut self, settings: CircuitBreakerConfig) -> Self {
        self.breaker = Some(settings);
        self
    }

    #[cfg(any(feature = "follower", feature = "controller"))]
    pub(crate) fn breaker_settings(&self) -> CircuitBreakerConfig {
        self.breaker.clone().unwrap_or_default()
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
    /// defaults of [`Self::with_overload_thresholds`] apply. A holder handed no
    /// defaults records it and lays nothing, as does the same value again.
    /// Returns how many objects were laid again. Where it moved, each engine's
    /// row that names none for a signal the defaults state is laid again from
    /// its row read back, in its object's place, with no overload verdict (its
    /// own threshold's too) until the next load report. Each lay's status is
    /// settled as after [`Self::upsert`]: `leads`, asked in the turn under the
    /// object's lock and again under the store's, must take none of the three
    /// (no read, write or status call of the holder). Where it holds the table
    /// is told the object's status, else the object takes its row's.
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
            // Built again of what its worker is now. This lay writes no row, so
            // the entry keeps the models its row stated, as a later write hands
            // the store ([`Self::row_before`]).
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

    #[cfg(feature = "controller")]
    fn judges_overload(&self, worker: &dyn Worker) -> bool {
        worker.metadata().overload.is_enabled() && self.dials(worker)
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
        let lent = |fact: &FixedFacts| {
            #[cfg(test)]
            ROW_LENT_READS.with(|reads| reads.set(reads.get() + 1));
            fact.id == Some(id)
        };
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

    /// The number this host's controller reads the workers of `list` held to
    /// the runtime `held` ([`FixedFacts::demands`]) by: a row's registered
    /// runtime, else the number it told of the row's runtime over its transport
    /// ([`WorkerFacts::wire_number`]).
    ///
    /// [`HeldRows::AsStated`] where the list carries no facts,
    /// [`HeldRows::Number`] where one number reads every held worker's row.
    /// [`HeldRows::NoNumber`] where none is held, a held worker stands for no
    /// row here, a held row states no runtime and was told no number, two
    /// numbers read them, or a registration stated the number and it reads a
    /// worker not held. A told number is made of a row's runtime and transport,
    /// so no other worker is read for it.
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

    /// Lay a cut's rows whole. A `gone` row's object ends first, unless a cut
    /// row takes its URL: then at that row's put (by `old`) or after the lays,
    /// so a model of two workers or more whose addresses the cut names under
    /// other ids keeps one at every registry write. A row its object does not
    /// state (revision and facts: a history may reuse an id) is laid again.
    fn reconcile(&self, rows: &[WorkerRow], gone: Vec<WorkerId>, old: OldLife) {
        let taken: HashSet<&str> = if gone.is_empty() {
            HashSet::new()
        } else {
            rows.iter().map(|row| row.facts.key.as_str()).collect()
        };
        let replaced = |id: &WorkerId| self.object_of(*id).is_some_and(|w| taken.contains(w.url()));
        self.registry.batch_membership(rows.len() + gone.len(), || {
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
        });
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

    /// [`Self::copy_status`] for an entry that stands alone: the registry holds
    /// no object under `id`. A status written on the entry's object would
    /// publish its worker's series, so where the table's status differs the
    /// entry takes an object built again from its row in that status. Nothing
    /// is registered or told.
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

    /// Date the status of the object under `id` behind a status write of the
    /// holder's, under the object's mutation lock, with the status it holds
    /// there ([`mod@since`] states the rules). The registry is told no status
    /// and sends no event. Every status the holder writes or tells is dated
    /// here, by [`Self::status_under`] or [`Self::copy_status`].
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

    /// Drop the object held for row `id`, if any. An entry that stands alone
    /// leaves with the id the registry reserved for its URL, released only
    /// where the URL still names that id: where another writer took the object
    /// out, the URL's id is one a put reserved since, for that put's object.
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

    /// Lay `row`'s object, built from the row; `old` is what the put does with
    /// an object another row holds under the URL. Under a watcher's snapshot, a
    /// row that reads pending as built is admitted anew under any id, its own
    /// too: a cut trusts no held id. A drain's mark on the row's own object
    /// survives it, and the replacement reads draining.
    fn lay(&self, row: &WorkerRow, old: OldLife) {
        self.put(row, self.build(row), old);
    }

    /// State the entry of `row`'s standing object again from the row: its maker
    /// and admission time. The caller found the row's facts and revision to be
    /// the ones its object states ([`Self::stands`]), so the registry is not
    /// written, and the object and its count stay. An entry alone takes no rank
    /// or lane.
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

    /// Build `row`'s object for a lay that writes no row, `row` read back off
    /// the holder's object: of that object's labels, sharing its KV transfer
    /// engine state ([`BasicWorker::share_kv_engine_state`]). Built of the
    /// read-back labels it would hold a re-read id as built, which no tell
    /// ([`Self::tell_engine_id`]) would then write.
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

    /// Build `row`'s object for a write that changes the row in place. Where
    /// the row states the standing object's id in force, or neither holds one,
    /// it shares that object's KV transfer engine state; else it holds the
    /// row's id, marked for a re-read where the standing object owed one or
    /// held an id no row states ([`untold_engine_id`]).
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
        let found = match &row.maker {
            Registrant::Provider(by) if by.provider() == DISCOVERY => Some(by.key()),
            _ => None,
        };
        if let (Some(original), Some(credential)) = (found, &self.found) {
            worker = worker.discovery_api_key(original, credential);
        }
        // Only discovery's own rows take its credentials and cache. Both caches
        // use HTTP/2 only where enabled and the row says the worker answered it.
        let found_clients = self.found_clients.as_ref().filter(|_| found.is_some());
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

    /// [`Self::put_beside`] with the row's own remainder. A hand-on whose
    /// object reads pending as built is admitted anew in the same write, so no
    /// probe of the old life lands between; one that does not keeps its counts.
    /// The writer lays the row's told status behind the put
    /// ([`Self::copy_status`]); the table is told nothing here.
    fn put(&self, row: &WorkerRow, object: Arc<dyn Worker>, old: OldLife) {
        // Read off the object as built: behind the registry's write it
        // reads the status it was handed.
        let anew = old == OldLife::HandsOn && object.status() == ObjectStatus::Pending;
        let old = if anew { OldLife::HandsOnAnew } else { old };
        self.put_beside(row, object, RowRemainder::of(row), old);
    }

    /// Put `object` in the registry as `row`'s, with `beside` its remainder, in
    /// place of the object under the row's URL (its id, running state and
    /// status) or under a new id. A row its host does not dial is put alone
    /// ([`Self::put_alone`]). The entry is written first, for the event.
    ///
    /// # Invariants
    /// - Another row's object under the URL ends first by [`OldLife::Ends`];
    ///   else only its entry leaves, and the registry lays `object` over it.
    /// - That write clears the other row's drain mark unless `object` reads
    ///   draining; the row's own or an entryless object keeps its mark.
    /// - The row's own object under another URL ends first: one object a row.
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
        let mut handed = false;
        if let Some(other) = self.standing(&id).filter(others) {
            if old == OldLife::Ends {
                self.end(other.row);
                id = self.registry.reserve_id_for_url(&row.facts.key);
            } else {
                handed = true;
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
        // A drain's mark the row does not tell goes where another row's object
        // hands on: it is a removal's. A next life admitted anew counts its
        // probes anew and reads pending unless such a mark stands.
        let told_draining = object.status() == ObjectStatus::Draining;
        let clear_drain = handed && !told_draining;
        // A controller may have a newer verdict on the old handle. Wait out
        // that write and mark the fresh runtime so the registry transfers
        // its count without lowering the flag during the swap. A verdict
        // stands only on the thresholds that made it.
        #[cfg(feature = "controller")]
        if let Some(old) = standing.as_ref().filter(|old| {
            self.judges_overload(object.as_ref()) && same_thresholds(&old.object, &object)
        }) {
            let previous = &old.object;
            let carry = |worker: &Arc<dyn Worker>| {
                if Arc::ptr_eq(worker, previous) && worker.is_overloaded() {
                    if let Some(state) = object.runtime_state() {
                        state.set_overloaded(true);
                    }
                }
                ((), None)
            };
            self.registry
                .apply_if_revision(&id, previous.revision(), carry);
        }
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
        if standing.is_some() || left.is_some() {
            // Behind the registry's write the object counts on the running
            // state it took there: the entry answers its own count.
            self.held.write().replace(row.id, Some((id, laid)));
        }
    }

    /// [`Self::put_beside`] for a row its host does not dial
    /// ([`Self::follow_as`]): the entry alone, no object registered, so no list
    /// of the host holds the worker. What stood for the row, and an object
    /// another writer left under the URL, go first. `object`, the row's record,
    /// is never dialed, bound or probed; the entry takes no rank or KV lane.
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
}

/// Whether two objects judge overload by the same thresholds.
#[cfg(feature = "controller")]
fn same_thresholds(one: &Arc<dyn Worker>, other: &Arc<dyn Worker>) -> bool {
    one.metadata().overload == other.metadata().overload
}

/// A removal of row `id`: `told`, the store's write, then `behind` where it
/// answers yes; answers what `told` does. Where a step unwinds, `behind` runs
/// as after a yes (again, if begun) unless the store still holds the row; a
/// fault there is [`contained`], then the unwinding resumes. Counted in
/// `leaving` from before `told` until `behind` returns or the row stands.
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
    /// `generation`'s workers of `role` (a single request's: [`Role::Single`]
    /// alone), in the registry's order, lent with what the holder's rows say of
    /// each ([`FixedFacts`]). A member with no row's object here is left out
    /// and counted ([`Self::unstated`]), so a decision's target names a worker
    /// by its row's id and its place in the lent list.
    ///
    /// Cut once, at the first ask of a membership generation, and inherited by a
    /// generation published again via [`Generation::again`] with fresh cells. A write
    /// that moves a fact the generation carries gives its row a new object,
    /// which publishes a generation that reads it; a raw store write that moves
    /// one publishes where a cut laid whole lays the row again. The first ask
    /// takes no lock under the entry's read lock, and the holder asks no list
    /// and calls nothing of the engine while writing it: no wait is a cycle.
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

    /// The hash ring over `generation`'s workers, as a gateway lays its own over a model's workers
    /// ([`MembersRing`]): the workers of the lists [`Self::lent`] lends, each once, named by the id
    /// its row states. A host that decides for gateways lends it to the decision of a request whose
    /// gateway states its place on that ring.
    ///
    /// Laid once, at the cut's first ask of it, after its lists are cut ([`Self::lent`]), and
    /// shared across policy-only republishes: a cut none of whose requests states a place lays
    /// none.
    ///
    /// `model` is the name the asking request states. The holder keeps the ring it laid last under
    /// the name the registry finds the generation by, so an alias and its model keep one ring. It
    /// keeps [`RINGS_KEPT`] names, and lays a name's next ring over its kept one: the workers both
    /// generations hold keep their points, and only the ones that joined are hashed
    /// ([`MembersRing`]). A name's first ring is laid whole, and so is the ring of a name the
    /// holder keeps no more.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn ring<'a>(&self, generation: &'a Members, model: &str) -> &'a MembersRing {
        // The name of a ring this ask lays. Only a lay reads the registry
        // for it: an ask that finds the ring laid reads nothing.
        let mut laid: Option<Box<str>> = None;
        let before = || {
            let name = self.registry.resolve_model_alias(model);
            let name: Box<str> = name.as_deref().unwrap_or(model).into();
            let rings = self.rings.lock();
            let kept = rings.iter().find(|(kept, _)| *kept == name);
            let kept = kept.map(|(_, ring)| Arc::clone(ring));
            laid = Some(name);
            kept
        };
        let ring = generation.ring(|members| self.fixed_facts(members), before);
        if let Some(name) = laid {
            let mut rings = self.rings.lock();
            rings.retain(|(kept, _)| *kept != name);
            rings.insert(0, (name, Arc::clone(ring)));
            rings.truncate(RINGS_KEPT);
        }
        ring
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

    /// What `row` states for a request's hard demands, as a lent list carries it. A controller's
    /// holder numbers the runtime of a row that states none ([`Self::numbering_wires`]). A row
    /// whose block states nothing is read for references and pipeline by its labels.
    fn demands_of(&self, row: &RowRemainder, worker: &dyn Worker) -> DemandFacts {
        let stated = row.demand_facts;
        let runtime = match stated.runtime {
            0 if self.numbers_wires => wire_number(&row.engine_kind, row.wire_modes),
            runtime => runtime,
        };
        let blank = stated == DemandFacts::default();
        let (cache_salt, extra_key) = labels::cache_partition_support(worker);
        DemandFacts {
            runtime,
            references: stated.references || (blank && labels::accepts_media_refs(worker)),
            host_pipeline: stated.host_pipeline || (blank && labels::runs_gateway_pipeline(worker)),
            window: stated.window,
            decoding: stated.decoding,
            realtime: worker.is_realtime_capable(),
            support: RouteSupport {
                cache_salt,
                extra_key,
                stripped_decode: *worker.worker_type() == WorkerType::Decode
                    && labels::worker_takes_stripped_refs_side(worker),
                media_hints: labels::worker_applies_hints(worker),
                media_detail: labels::worker_takes_item_detail(worker),
            },
        }
    }

    /// What the holder's rows say of each of `members`, in order; `None`,
    /// counted, for a member with no row's object here. Images are the row's
    /// word, but a decode of a runtime that a gateway's own encode stage holds
    /// to no such word is lent as taking images ([`lends_images`]). Realtime is
    /// asked of the object: no row states it beside its labels.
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
                    demands: self.demands_of(&laid.remainder, member.as_ref()),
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
    /// `mode`: each worker's class by its place in the list as lent
    /// ([`Self::lent`]), and the table of the classes that pair. A member the
    /// lists leave out has no class.
    ///
    /// The classes are the store's pairing rule ([`PairClasses::derive`]) over
    /// each lent worker's row: its wires, engine kind and pairing descriptor,
    /// or for none, what its object offers
    /// ([`pairing_descriptor`](super::pairing_descriptor)). The prepared-input
    /// contract is the object's alone. A worker whose row's object was replaced
    /// or ended first takes class `0`. Derived at a mode's first ask with the
    /// entry's lock let go, and kept as the lists are.
    #[must_use]
    pub fn pair_classes<'a>(&self, generation: &'a Members, mode: Pairing) -> &'a PartnerClasses {
        let cut = generation.cut_or_init(|members| self.fixed_facts(members));
        cut.pair_classes(mode, || self.derive_pairs(generation, mode))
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
        // A pairing fact that is the object's to state (each of a row with no
        // descriptor; every prepared-input contract) is read off it: the row's
        // labels and engine kind under the worker's own rule.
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

    /// What an encode request's decision reads beside `generation`'s encoder
    /// and prefill lists: each encoder's facts and each prefill's encode class,
    /// one entry a worker by its place as lent ([`Self::lent`]), so a host
    /// hands both with the lists
    /// ([`EncodeLists::facts`](crate::engine::EncodeLists::facts),
    /// [`EncodeLists::prefill_classes`](crate::engine::EncodeLists::prefill_classes)).
    ///
    /// The classes are the engine's encode rule ([`EncodeClasses::derive`])
    /// over each lent worker's engine kind and encode offer. A worker whose
    /// row's object was replaced or ended first states no end: an encoder of
    /// class `0`, which takes no item, and a prefill no encoder hands to. With
    /// no prefill lent, an encoder keeps its end's class.
    #[must_use]
    pub fn encode_columns<'a>(&self, generation: &'a Members) -> &'a EncodeColumns {
        let cut = generation.cut_or_init(|members| self.fixed_facts(members));
        cut.encode_columns(|| self.derive_encode(generation))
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
        #[cfg(all(test, feature = "controller"))]
        REMAINDERS_CALLS.with(|calls| calls.set(calls.get() + 1));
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

#[cfg(all(test, feature = "controller"))]
thread_local! {
    static ROW_LENT_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REMAINDERS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "controller"))]
pub(crate) fn take_row_lent_reads() -> usize {
    ROW_LENT_READS.with(|reads| reads.replace(0))
}

#[cfg(all(test, feature = "controller"))]
pub(crate) fn take_remainders_calls() -> usize {
    REMAINDERS_CALLS.with(|calls| calls.replace(0))
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/objects/tests/mod.rs"]
pub(super) mod tests;
