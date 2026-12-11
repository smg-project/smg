//! The operators' snapshot (`docs/design-controller.md`, "On main, call
//! by call"): the control scope's read of
//! what this replica holds, a slice at a time, under the header every
//! snapshot carries. This build serves the contract's nine slices: the
//! worker rows, their health, their load reports, the leases in flight,
//! the spec's status, the plugins, the gateways, the cache index's
//! summary, and where the sessions a call asks are pinned.
//!
//! **A request that names no slice asks for every one.** The sessions
//! slice tells the keys a call states, so such a request is told the keys
//! it states, and no session row where it states none. A slice this
//! replica cannot tell is refused by its name, never answered empty: an
//! empty slice reads as a controller that holds nothing of the kind. So
//! a request that names no slice is refused where one that names that
//! slice is: by a controller with no spec source, for the spec's status,
//! and by a standby, for its leader's own state.
//!
//! **A standby that is synced with its leader's log serves four slices**:
//! the worker rows, the spec's status, the plugins and the cache index's
//! summary. The rows and the status are its leader's, as the log told
//! them. The plugins are the ones its own catalog was handed, and the
//! summary is of its own tables. The other five are its leader's own
//! state, which no entry of the log carries: a request that names one is
//! refused whole, by the slices' names
//! ([`SnapshotQuery::refused_by_a_standby`]). A standby that answered one
//! would tell what it holds itself: the health of a worker nobody there
//! observed, and no report, no lease and no session.
//!
//! One answer of zeros is not that refusal's case. The cache index's
//! summary reads five zeros for a holder of worker objects that was handed
//! no KV tables. The stock controller hands its holder the tables, so its
//! zeros say an index that holds nothing. A host that hands none reads the
//! same zeros, and they say nothing of an index.
//!
//! The answer is redacted ([`snapshot`]). Identifiers in clear are
//! an admin's to ask and this build holds no role, so that request is
//! refused by its name: it is never answered redacted in silence.
//!
//! The rows are bounded twice: by the caller's `limit`, and by the bytes
//! of a watch's page whatever the caller asked, so the answer fits a frame.
//! `truncated` says that a bound left a row out. The rows come in the order
//! of their registration keys, so a cut answer names the same rows at each
//! call while the rows stand.
//!
//! The health and the loads slices tell of the workers the worker rows
//! name: the same models, the same order, the same limit. A health row is
//! what a decision reads of the worker object at the take
//! ([`records::object_stated`]), with the count of the gateways whose veto
//! stands on the worker; the worker rows keep the status the log told. A
//! load sample is the worker's report as a decision's record states it
//! ([`load_row`]): the report's ranks summed, aged at the take. A worker
//! the load monitor holds no report of has none. A row whose object left
//! since the rows were read is in neither slice: a worker row with no
//! health row means that, and never a cut.
//!
//! A health row's `probe_failures` is the worker object's own count of
//! failed probes in a row. Its `since_ms` is how long the worker's status
//! has stood at this replica, at least ([`health_row`]).
//!
//! **One page's bytes bound a worker's parts together** ([`rows`]): its
//! worker row, its health row and its sample are measured as one row, so
//! the answer fits a frame whatever slices are asked, and every slice asked
//! ends at the same worker.
//!
//! The two slices are this replica's own state since it took the lead: its
//! load monitor's reports, the vetoes its sessions told, its engine's
//! verdicts. None of it is the log's: a standby serves the worker rows,
//! and these two slices do not ride along.
//!
//! **The leases slice tells each side in flight**: a side that is issued
//! or dispatched, a row a side, so a pair's lease is two rows of one id. A
//! side that is chosen, completed or released is not told. The rows come
//! the longest on file first ([`MemoryStore::longest_on_file`]), and a cut
//! keeps those. With models named, they are the sides on the workers that
//! serve one.
//!
//! [`LEASE_ROWS`] rows and half a page's bytes bound the slice apart from
//! the worker rows, so the answer fits a frame with both asked. The leases
//! are this replica's own state too: no entry of the log carries a lease.
//!
//! **The gateways slice tells each gateway the presence table holds**
//! ([`gateway_rows`]): one whose session stands, and one inside its grace
//! period. The rows come by the gateways' names, bytewise, and `limit`
//! keeps the first of that order. A quarter of a page's bytes bounds the
//! slice ([`GATEWAYS_BYTES`]). Models name no gateway: the slice tells
//! every gateway whatever models are asked.
//!
//! A row's `leases` counts the gateway's leases on file at this replica
//! with a side in flight ([`MemoryStore::in_flight_by_gateway`]). A pair's
//! lease counts one, where the leases slice tells it as two rows of one
//! id. Each file keeps that count as its leases are filed and end, so the
//! slice reads no lease for it.
//!
//! The gateways are this replica's own state too: no entry of the log
//! carries a presence row. On a standby the leases and the gateways do not
//! ride along either.
//!
//! **The plugins slice tells each plugin this replica's catalog was
//! handed** ([`plugin_rows`]): its name, the digest of the bytes it was
//! loaded from, what stands of it, its traps, its budget hits, its
//! declines and whether its breaker is open. The rows come in the order
//! the host handed the plugins over, which stands while the process does,
//! and `limit` keeps the first of that order. A sixteenth of a page's
//! bytes bounds the slice ([`PLUGINS_BYTES`]). Models name no plugin: the
//! slice tells every plugin whatever models are asked.
//!
//! The stock controller hands its catalog no plugin, so its slice is
//! empty, and that is true of it. A row's `state` is empty in this build:
//! a plugin can be asked for no dump yet.
//!
//! The plugins are this replica's own, a standby's too: each replica
//! loads its own, and a row's counts are of the decisions this replica
//! made. The read takes no lock and waits for no decision ([`Shown`]).
//!
//! **The cache index's summary is five counts and no row**
//! ([`kv_summary`]): the indexes the workers' cache events write, their
//! rows, their blocks, and how many rows are live or resyncing. With models
//! named it tells those models' indexes. It never sets `truncated`. Each
//! replica's streams feed its own tables, a standby's too: the summary is
//! what this replica's streams wrote, and no entry of the log carries a
//! block.
//!
//! **The sessions slice tells where the keys a call asks are pinned**
//! ([`session_rows`]), and never the table, which holds up to 4,194,304
//! keys. A call asks [`SESSION_KEYS`] keys at most, each a session's value
//! (`session_keys`). The slice named with no key is refused by that
//! field's name, and so are keys stated beside other slices' names: an
//! empty slice would read as a controller that holds no pin. A request
//! that names no slice asks this one by the keys it states.
//!
//! A key tells one row for each pin a decision at the take finds: its
//! preferred worker first, its failover behind it. A key the table does
//! not hold tells none, and neither does one past its end or one that
//! holds no pin. The rows come in the order the keys are asked, a key
//! asked twice told once, and `limit` keeps the first of them. A row
//! measures 30 bytes at its largest, so the 256 rows of a call are under
//! 8 KiB and no bound of bytes cuts them.
//!
//! A row's `idle_ms` counts from the last decision that read its key. Its
//! `dp_rank` is the rank its worker's row states, and 0 where that worker
//! left: a pin stands for a time behind its worker. Its `model` reads
//! empty: the table keeps a session's value, which holds its model's name
//! no more. Models name no session: the slice tells each key asked
//! whatever models are asked. The pins are this replica's own state too:
//! no entry of the log carries one.
//!
//! The rows come by one of three roads ([`read`]). A cut kept at the log's
//! last watched write is shared with no copy, as a watch's start shares it
//! ([`Feed::rows_at_head`](super::workers::watch_workers::Feed::rows_at_head)).
//! Where another call is let in or a watch is open, the first read at a
//! place cuts every row from the worker objects and keeps the copy, and
//! each read that starts there shares it: calls that come together take the
//! holder's turn once a write, as watches do. A call with no limit and no
//! models takes that road too, alone or not: it would copy every row
//! anyway, and a call let in while it runs shares the copy. The last call
//! out lets the copy go where no watch is open to share it
//! ([`Readers::snapshot`]): a copy of every row is held only while a reader
//! can share it. Any other call that is alone with no watch open reads the
//! rows it may tell and keeps nothing ([`Objects::rows_serving`]): its
//! limit's worth, or every row its models serve where it states no limit.
//!
//! A copy holds two locks, one after the other taken. The holder's turn
//! is held for the rows: a registration call's write, a standby's applier
//! and a door's read of a row wait for the copy there. The store's
//! membership lock is held inside it for the log's place and one status a
//! row: a status tell and the store's other writes of that lock wait for
//! that alone. No decision takes either. Whatever waits does so on the
//! thread that brought it.
//!
//! The health and the loads slices take two more, each alone and neither
//! under another. The store's health lock is held for one pass over the
//! standing vetoes: a session's veto frame waits there, and no decision
//! takes that lock. The holder's entries are read under their lock, shared,
//! for one object at a time and once a row, whichever of the two slices is
//! asked. A row's writer waits for one object's read, and the readers of
//! the entries, a list's columns among them, share it.
//!
//! **The leases and the gateways slices take a lock a decision takes**:
//! the turn of each file of leases, one file at a time. The leases slice
//! holds it for one pass over a bounded part of the file. The gateways
//! slice reads no lease. It holds the turn for one lookup a gateway it
//! tells, in the count the file keeps, 4,096 gateways a hold at most.
//!
//! That file's deciding thread waits for the hold at its next issue, as
//! does a session's frame that is applied in place, and nothing of another
//! file waits. The call is an operator's: no timer, no watch and no health
//! read asks either slice.
//!
//! A call that asks both slices takes each file's turn twice, one after
//! the other and never both at once. The two slices of one answer are read
//! at two instants: a lease that ends between them stands in one and not
//! in the other.
//!
//! A file past the bound of a pass is read that far for the leases, and
//! the answer says `truncated`. Each call reads from the table's start, in
//! the table's order, and no call goes on where another stopped. That
//! order is no order of age. The rows are then the longest on file of the
//! part read: a side in the rest is not told, however long it waits. A
//! gateway's count is kept and not read from the leases: it is whole
//! whatever a file holds, and sets no `truncated`.
//!
//! The lease rows name their gateways from the presence table, behind the
//! last file's turn. Its lock is taken once for each gateway among the
//! rows, for one row's name.
//!
//! The gateways slice takes that lock once, and one lock more behind it,
//! neither under another. The presence table's is held for a copy of each
//! row's plain fields. A `Hello`, a session's end, a veto frame, a
//! `SpecAck`, the table's sweep and a read of the spec's acknowledgements
//! wait there. So does a decide stream at its open, and at its first
//! request under a new term.
//!
//! That read applies the take's rule first, as a `Hello`, a decide
//! stream's read and the sweep do: behind a take it starts each gone
//! gateway's period again. Then it copies and writes nothing.
//!
//! The lock of the open decide streams' counts is held for a copy of them:
//! a decide stream's open and its end wait there. No decision of a placed
//! stream takes either lock. The files' turns come behind both, for the
//! counts of the gateways the limit keeps. The rows are ordered, built and
//! measured under no lock.
//!
//! The summary takes the KV tables' table lock for one copy of the lanes'
//! ids and nothing else. Then it finds a lane under that lock and reads it
//! under the lane's own, a lane at a time and never one under the other. A
//! request decided under a document that reads a block takes that table
//! lock once, for its model's block size: it can wait for the one copy. A
//! cache event's batch waits for one lane's read.
//!
//! **The sessions slice takes a lock a decision takes too**: the lock of
//! the session table's shard that holds a key, for one lookup, a key at a
//! time. A decision of a key in that shard waits for that lookup. The read
//! writes nothing: no key's idle time is renewed, no entry is made and no
//! sweep runs. The ranks are read behind the last lookup, off the holder's
//! entries, under their lock, shared.
//!
//! **One snapshot is taken at a time, off the runtime's workers**
//! ([`in_turn`]): one operator's copy is made at a time, and the take itself
//! holds no thread a stream of the listener runs on. A watch's open and a
//! standby's base copy by themselves, in no turn.
//!
//! No standby is restored from the answer: redacted, and cut where a bound
//! bit, it names no place of the log.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use prost::encoding::message;
use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::{
    identity::basic::Worker, load::state::LoadSnapshot, worker::WorkerStatus as ObjectStatus,
};
use tonic::Status;

use super::{
    decide::Streams,
    gateways::{Gateways, Seen},
    policy::generations::Generations,
    wire,
    workers::watch_workers::Readers,
};
use crate::{
    document::operator::snapshot::{self, Rows, WorkerRowsQuery},
    engine::{
        records,
        view::{Health, Session, SignalSource, WorkerId},
    },
    load::{load_report::oldest_sample, load_row},
    plugins::{grpc::view, shared::Shown},
    service::proto::{self, snapshot_request::Slice},
    store::{memory::SideOnFile, GatewayId, MemoryStore},
    worker_host::{Members, Objects},
};

/// Every slice of the contract, in its order.
const SLICES: [Slice; 9] = [
    Slice::Workers,
    Slice::Health,
    Slice::Loads,
    Slice::Sessions,
    Slice::Leases,
    Slice::Spec,
    Slice::Plugins,
    Slice::KvIndex,
    Slice::Gateways,
];

/// The refusal of identifiers in clear.
const PLAIN: &str =
    "plain_identifiers: identifiers in clear are an admin's to ask, and this build holds no role";

/// The refusal of the spec slice by a controller that was given no spec
/// source, in the spec calls' own words.
const NO_SOURCE: &str =
    "slices: SLICE_SPEC is not served by a controller started with no spec source";

/// How many snapshots may wait their turn behind the one that is taken: a
/// call past them is told to ask again.
pub(crate) const SNAPSHOTS_WAITING: usize = 32;

/// The lease rows one answer holds at most, whatever is asked. A row
/// measures 346 bytes at its largest, with a gateway's name of 253 bytes
/// and every number at its widest: 3,000 such rows are under
/// [`LEASES_BYTES`].
const LEASE_ROWS: usize = 3_000;

/// The bytes the lease rows of one answer measure at most: half a page's.
/// A page of worker rows with their health and their loads, the leases and
/// the spec's status together stay under the 4 MiB of a frame.
const LEASES_BYTES: usize = snapshot::PAGE_BYTES / 2;

/// The bytes the gateway rows of one answer measure at most: a quarter of
/// a page's. A page of worker rows with their health and their loads is
/// 2 MiB, the leases 1 MiB, the gateways 512 KiB and the plugins 128 KiB
/// ([`PLUGINS_BYTES`]). That leaves 384 KiB of a frame's 4 MiB to the
/// spec's status, the session rows, the header and a first worker row
/// past its page.
const GATEWAYS_BYTES: usize = snapshot::PAGE_BYTES / 4;

/// The bytes the plugin rows of one answer measure at most: a sixteenth
/// of a page's, 128 KiB. A row measures 182 bytes under a name of 63
/// bytes with every number at its widest: 720 such rows are under the
/// bound. No rule bounds a plugin's name, so the bound is of bytes and
/// cuts whatever a name measures.
const PLUGINS_BYTES: usize = snapshot::PAGE_BYTES / 16;

/// The session keys one call asks at most. A key tells two rows at most,
/// and a row measures 30 bytes at its largest: the rows of a call are
/// under 8 KiB.
pub(crate) const SESSION_KEYS: usize = 128;

/// Whether `slice` tells a leader's own state, which no entry of the log
/// carries: the workers' health, their load reports, the sessions' pins,
/// the leases in flight and the gateways. A standby holds none of its
/// leader's.
const fn leaders_own(slice: Slice) -> bool {
    matches!(
        slice,
        Slice::Health | Slice::Loads | Slice::Sessions | Slice::Leases | Slice::Gateways
    )
}

/// The bit of `slice` in a set of slices: its number in the contract.
fn bit(slice: Slice) -> u32 {
    1 << i32::from(slice)
}

/// The slices `keep` keeps, by the contract's names and in its order.
fn names(keep: impl Fn(Slice) -> bool) -> String {
    SLICES
        .into_iter()
        .filter(|slice| keep(*slice))
        .map(|slice| slice.as_str_name())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Takes a snapshot off the runtime's workers, in the turn of `readers`
/// ([`Readers::snapshot`]), which is held until the take ends. The
/// readers let their kept cut go when the last place goes back, including
/// where a caller leaves while it waits.
pub(super) async fn in_turn<T: Send + 'static>(
    readers: &Arc<Readers>,
    take: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Status> {
    let Some(held) = readers.snapshot().await else {
        return Err(Status::resource_exhausted(format!(
            "{SNAPSHOTS_WAITING} snapshots wait their turn: ask again later"
        )));
    };
    tokio::task::spawn_blocking(move || {
        let _held = held;
        take()
    })
    .await
    .map_err(|join| Status::internal(format!("the snapshot did not end: {join}")))
}

/// What a snapshot's caller asked for, once the request holds this build's
/// rules ([`asked`]).
#[derive(Debug)]
pub(crate) struct SnapshotQuery {
    workers: bool,
    health: bool,
    loads: bool,
    leases: bool,
    spec: bool,
    plugins: bool,
    gateways: bool,
    kv_index: bool,
    /// The keys asked of the sessions slice, each once and in the
    /// request's order. None where the slice is not asked: the slice named
    /// with no key is refused ([`session_keys`]), and a request that names
    /// no slice asks it by the keys it states ([`asked`]).
    sessions: Vec<Session>,
    rows: WorkerRowsQuery,
}

/// What the health, the loads, the sessions, the leases, the gateways and
/// the cache index's summary read beside the rows. They are the worker
/// objects and their KV tables, the store's standing vetoes, its files of
/// leases and its engine's session table, and the load monitor's reports.
/// The presence table and the open decide streams' counts stand beside
/// them.
pub(crate) struct Held<'a> {
    pub(crate) objects: &'a Objects<Members>,
    pub(crate) store: &'a MemoryStore,
    pub(crate) loads: &'a LoadSnapshot,
    pub(crate) gateways: &'a Gateways,
    pub(crate) streams: &'a Streams,
}

impl SnapshotQuery {
    /// Whether the leases are asked by models: the take then reads every
    /// row that serves one, for the set of their workers.
    fn leases_by_models(&self) -> bool {
        self.leases && !self.rows.models.is_empty()
    }

    /// The refusal of the spec slice, by its name, where the controller was
    /// given no spec source (`bound` says whether it was). The handler
    /// reads it ahead of the turn, as it reads each rule of the request: a
    /// refused call takes no place.
    pub(crate) fn sourced(&self, bound: bool) -> Result<(), Status> {
        if self.spec && !bound {
            return Err(Status::unimplemented(NO_SOURCE));
        }
        Ok(())
    }

    /// Whether this request asks `slice`. The match names every slice of
    /// the contract: one the contract gains does not build here until its
    /// step says how a request asks it, so none is answered empty in
    /// silence.
    const fn asks(&self, slice: Slice) -> bool {
        match slice {
            Slice::Unspecified => false,
            Slice::Workers => self.workers,
            Slice::Health => self.health,
            Slice::Loads => self.loads,
            Slice::Sessions => !self.sessions.is_empty(),
            Slice::Leases => self.leases,
            Slice::Spec => self.spec,
            Slice::Plugins => self.plugins,
            Slice::KvIndex => self.kv_index,
            Slice::Gateways => self.gateways,
        }
    }

    /// A standby's refusal of this request, in words: it asks a slice of
    /// its leader's own state ([`leaders_own`]), named here beside the
    /// slices a standby serves. `None` where it asks none of them. The
    /// request is refused whole: no slice is answered beside a refused one.
    pub(crate) fn refused_by_a_standby(&self) -> Option<String> {
        let own = names(|slice| leaders_own(slice) && self.asks(slice));
        (!own.is_empty()).then(|| {
            format!(
                "slices: a standby does not serve its leader's own state ({own}): it serves {}",
                names(|slice| !leaders_own(slice))
            )
        })
    }
}

/// The keys `stated` ask of the sessions slice, each once and in their
/// order, or the refusal by the field's name: the caller's error.
/// `sliced` says whether the request asks the slice: it names it, or it
/// names no slice and states a key ([`asked`]). The slice named with no
/// key is refused, and so are keys stated beside other slices' names: no
/// other slice reads them, and an answer with no session row would read
/// as a controller that holds no pin. A call asks [`SESSION_KEYS`] keys at
/// most, and 0 is no session's value.
fn session_keys(stated: &[u64], sliced: bool) -> Result<Vec<Session>, Status> {
    let refused = |why: &str| Err(Status::invalid_argument(format!("session_keys: {why}")));
    match (sliced, stated.len()) {
        (false, 0) => return Ok(Vec::new()),
        (false, _) => return refused("read by SLICE_SESSIONS alone, which is not asked"),
        (true, 0) => {
            return refused(
                "SLICE_SESSIONS tells where the keys asked are pinned, and none is asked",
            );
        }
        (true, count) if count > SESSION_KEYS => {
            return refused("a snapshot asks at most 128 session keys");
        }
        (true, _) => {}
    }
    let mut keys = Vec::with_capacity(stated.len());
    for &value in stated {
        if value == 0 {
            return refused("0 is no session's value");
        }
        let key = Session::from_raw(value);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    Ok(keys)
}

/// What `request` asks for, or the refusal of a field by its name, the
/// fields in the contract's order. A number that names no slice is the
/// caller's error. No slice named is every slice, and the sessions slice
/// by the keys the request states: it is not asked where none is stated.
/// Identifiers in clear are this build's: `UNIMPLEMENTED`. The models are
/// held to a watch's bounds: the list is read at each row. The session
/// keys come last ([`session_keys`]).
pub(crate) fn asked(request: proto::SnapshotRequest) -> Result<SnapshotQuery, Status> {
    let mut named = 0;
    for &number in &request.slices {
        match Slice::try_from(number) {
            Ok(slice) if slice != Slice::Unspecified => named |= bit(slice),
            _ => {
                return Err(Status::invalid_argument(format!(
                    "slices: {number} names no slice"
                )));
            }
        }
    }
    if request.slices.is_empty() {
        named = SLICES.into_iter().fold(0, |set, slice| set | bit(slice));
        if request.session_keys.is_empty() {
            named &= !bit(Slice::Sessions);
        }
    }
    if let Some(why) = WorkerRowsQuery::refused(&request.models) {
        return Err(Status::invalid_argument(format!("models: {why}")));
    }
    if request.plain_identifiers {
        return Err(Status::unimplemented(PLAIN));
    }
    let sessions = named & bit(Slice::Sessions) != 0;
    let sessions = session_keys(&request.session_keys, sessions)?;
    Ok(SnapshotQuery {
        workers: named & bit(Slice::Workers) != 0,
        health: named & bit(Slice::Health) != 0,
        loads: named & bit(Slice::Loads) != 0,
        leases: named & bit(Slice::Leases) != 0,
        spec: named & bit(Slice::Spec) != 0,
        plugins: named & bit(Slice::Plugins) != 0,
        gateways: named & bit(Slice::Gateways) != 0,
        kv_index: named & bit(Slice::KvIndex) != 0,
        sessions,
        rows: WorkerRowsQuery {
            models: request.models,
            // Zero leaves the bound of a page's bytes alone.
            limit: match request.limit {
                0 => usize::MAX,
                limit => usize::try_from(limit).unwrap_or(usize::MAX),
            },
        },
    })
}

/// The rows of one take, by the cheapest road that keeps calls that come
/// together at one copy a write. The readers of the feed say whether the
/// take shares a cut ([`Readers::cut`]): one kept at the log's head, with
/// no copy, or the one taken and kept where another call is let in or a
/// watch is open. A call with no limit and no models shares it too: it
/// would copy every row anyway, and a call let in while it runs shares the
/// copy. Any other call that is alone with no watch open reads the rows it
/// may tell and keeps nothing. Each read is the worker objects': their
/// holder cuts it. Where the leases are asked by models the lone read
/// keeps to no limit: every row that serves a model is read, for the set
/// of the leases' workers ([`serving`]).
pub(crate) fn read(
    asked: &SnapshotQuery,
    readers: &Readers,
    (objects, store): (&Objects<Members>, &MemoryStore),
) -> Rows {
    let every = asked.rows.limit == usize::MAX && asked.rows.models.is_empty();
    if let Some(cut) = readers.cut(every, objects, store) {
        return Rows::Shared(cut);
    }
    let limit = if asked.leases_by_models() {
        usize::MAX
    } else {
        asked.rows.limit
    };
    let (rows, serving) = objects.rows_serving(store, &asked.rows.models, limit);
    Rows::Told(rows, serving)
}

/// The snapshot `asked` for, as this replica holds it at `now` under
/// `term`: the header, then each slice asked. The rows are `read`'s. It is
/// called once where the worker rows, their health or their loads are
/// asked, or the leases by models, and never else: the slices tell of one
/// read. The leases are read first ([`lease_rows`]), and the gateways last
/// ([`gateway_rows`]): they read no worker row. The cache index is summed
/// behind them ([`kv_summary`]), and reads no worker row either. Nor do the
/// sessions, read behind the gateways ([`session_rows`]), and the plugins,
/// read off the catalog the generations validate over ([`plugin_rows`]).
///
/// The spec slice of a controller with no spec source is refused ahead of
/// the turn ([`SnapshotQuery::sourced`]), and the take keeps its own read
/// of the source, before a row is copied. The header's generation is the
/// spec slice's own where that slice is told: one read. The answer names
/// no place of the log, no id table and no document: it is no base a
/// standby starts from.
pub(crate) fn taken(
    asked: &SnapshotQuery,
    term: u64,
    controller_id: &str,
    read: impl FnOnce() -> Rows,
    held: &Held<'_>,
    generations: &Generations,
    now: Instant,
) -> Result<proto::Snapshot, Status> {
    let spec = if asked.spec {
        let status = generations
            .status()
            .ok_or_else(|| Status::unimplemented(NO_SOURCE))?;
        Some(wire::spec_status(status))
    } else {
        None
    };
    let of_workers = asked.workers || asked.health || asked.loads;
    let read = (of_workers || asked.leases_by_models()).then(read);
    // The leases' workers are read ahead of every turn of a file.
    let told = read.as_ref().filter(|_| asked.leases_by_models());
    let told = told.map(|read| serving(asked, read));
    let (leases, cut) = if asked.leases {
        lease_rows(asked, told.as_ref(), held, now)
    } else {
        Default::default()
    };
    let (workers, health, loads, truncated) = match read {
        Some(read) if of_workers => rows(asked, read, held, now),
        _ => Default::default(),
    };
    let (gateways, shed) = if asked.gateways {
        gateway_rows(asked, held, now)
    } else {
        Default::default()
    };
    let (sessions, short) = session_rows(asked, held, now);
    let (plugins, lost) = if asked.plugins {
        plugin_rows(asked, generations.catalog().plugins_shown())
    } else {
        Default::default()
    };
    Ok(proto::Snapshot {
        term,
        generation: spec
            .as_ref()
            .map_or_else(|| generations.generation(), |spec| spec.generation),
        controller_id: controller_id.to_owned(),
        workers,
        health,
        loads,
        sessions,
        leases,
        spec,
        plugins,
        gateways,
        kv_index: asked.kv_index.then(|| kv_summary(asked, held)),
        truncated: truncated || cut || shed || short || lost,
        ..proto::Snapshot::default()
    })
}

/// The rows of the sessions slice: where each key asked is pinned at
/// `now`, by the store's engine's session table. A key tells one row for
/// each pin a decision at that instant finds, its preferred worker first.
/// A key that holds no pin there tells none. The rows come in the keys'
/// order, the caller's limit of them at most, and whether the limit left a
/// row out comes with them. No key asked reads nothing and takes no lock.
///
/// Each key takes its shard's lock of the table for one lookup, which
/// writes nothing ([`SessionTable::told_at`]). The ranks are read behind
/// the last lookup, off the holder's entries ([`session_row`]).
///
/// [`SessionTable::told_at`]: crate::engine::SessionTable::told_at
fn session_rows(
    asked: &SnapshotQuery,
    held: &Held<'_>,
    now: Instant,
) -> (Vec<proto::SessionRow>, bool) {
    if asked.sessions.is_empty() {
        return Default::default();
    }
    let at = held.store.micros(now);
    let pinned: Vec<_> = held.store.deciding(|world| {
        let table = world.spec().engine().sessions();
        let told = |key: &Session| table.told_at(*key, at).map(|told| (*key, told));
        asked.sessions.iter().filter_map(told).collect()
    });
    let mut rows = Vec::with_capacity(2 * pinned.len());
    for (key, (pins, idle)) in pinned {
        let pins = pins.into_iter().filter(|pin| *pin != WorkerId(0));
        rows.extend(pins.map(|pin| session_row(key, pin, idle, held.objects)));
    }
    let short = rows.len() > asked.rows.limit;
    rows.truncate(asked.rows.limit);
    (rows, short)
}

/// A pin of the session `key` on the worker `pin`, as the sessions slice
/// tells it: `idle_micros` is the time since a decision last read the key.
/// The rank is the one the worker's row states, read off the holder's
/// entry of it, and 0 where the holder holds none: the worker left, and
/// its pin stands for a time behind it. The model reads empty: the table
/// keeps the session's value alone.
fn session_row(
    key: Session,
    pin: WorkerId,
    idle_micros: u64,
    objects: &Objects<Members>,
) -> proto::SessionRow {
    let stated = objects.object(pin);
    let stated = stated.and_then(|object| objects.remainder(&object));
    proto::SessionRow {
        key: key.get(),
        worker_id: pin.0,
        dp_rank: stated.map_or(0, |row| u32::from(row.dp_rank)),
        idle_ms: wire::millis(Duration::from_micros(idle_micros)),
        model: String::new(),
    }
}

/// The cache index's summary: the indexes of the models asked, and every
/// index where none is asked, as the worker objects' KV tables sum them.
/// Five counts and no row: no bound cuts it, and it never says
/// `truncated`. A holder that was handed no tables tells five zeros.
///
/// The tables' table lock is held for one copy of the lanes' ids. Then each
/// lane is found under it and read under the lane's own lock, with the
/// table's free.
fn kv_summary(asked: &SnapshotQuery, held: &Held<'_>) -> proto::KvIndexSummary {
    let tables = held.objects.kv_tables();
    let summed = tables.map(|tables| tables.summary(&asked.rows.models));
    let summed = summed.unwrap_or_default();
    proto::KvIndexSummary {
        blocks: summed.blocks,
        workers: summed.lanes,
        ranks_live: summed.live,
        ranks_resyncing: summed.resyncing,
        models: summed.indexes,
    }
}

/// The rows of the gateways slice: each gateway the presence table holds
/// at `now`, by its name, bytewise. They are the caller's limit of them at
/// most, and they stop short of [`GATEWAYS_BYTES`] whatever a name
/// measures. Whether a bound left a gateway out comes with them. Models
/// name no gateway.
///
/// Two locks are taken, each alone: the table's for a copy of its rows'
/// plain fields ([`Gateways::seen`]), then the open decide streams'
/// ([`Streams::held`]). The rows are ordered behind both.
///
/// Then the leases in flight of the gateways the limit keeps are read
/// ([`MemoryStore::in_flight_by_gateway`]): each file's turn alone, for one
/// lookup a gateway in the count the file keeps. No lease is read, and no
/// count cuts the answer. Where the limit keeps no gateway, no turn is
/// taken. The rows are built and measured behind the last turn.
fn gateway_rows(
    asked: &SnapshotQuery,
    held: &Held<'_>,
    now: Instant,
) -> (Vec<proto::GatewayRow>, bool) {
    let mut seen = held.gateways.seen(now);
    let streams = held.streams.held();
    // One name has one key, so no two rows of a table tie by name. The key
    // stands behind the name all the same, for an order that is whole.
    seen.sort_unstable_by(|one, other| {
        let (one, other) = (
            (&one.subject, one.gateway.0),
            (&other.subject, other.gateway.0),
        );
        one.cmp(&other)
    });
    let mut cut = seen.len() > asked.rows.limit;
    seen.truncate(asked.rows.limit);
    // Named before the first turn: the read lays no entry under one.
    let mut leases: FxHashMap<GatewayId, u32> =
        seen.iter().map(|gateway| (gateway.gateway, 0)).collect();
    held.store.in_flight_by_gateway(&mut leases);
    let mut rows = Vec::with_capacity(seen.len());
    let mut bytes = 0_usize;
    for gateway in seen {
        let in_flight = leases.get(&gateway.gateway).copied().unwrap_or(0);
        let row = gateway_row(gateway, &streams, in_flight, now);
        bytes = bytes.saturating_add(message::encoded_len(13, &row));
        if bytes > GATEWAYS_BYTES {
            cut = true;
            break;
        }
        rows.push(row);
    }
    (rows, cut)
}

/// A gateway as the gateways slice tells it at `now`. The row holds its
/// name in clear, the generation its latest session last accepted and the
/// decide streams it holds open at this replica. It holds what its latest
/// `Hello` said of its zone and its protocol. Its idle time counts from
/// the end of its last session, and reads zero while one stands. `leases`
/// is the store's count of its leases with a side in flight.
fn gateway_row(
    seen: Seen,
    streams: &FxHashMap<GatewayId, u32>,
    leases: u32,
    now: Instant,
) -> proto::GatewayRow {
    proto::GatewayRow {
        acknowledged_generation: seen.accepted,
        decide_streams: streams.get(&seen.gateway).copied().unwrap_or(0),
        leases,
        idle_ms: seen
            .gone
            .map_or(0, |gone| wire::millis(now.saturating_duration_since(gone))),
        protocol: seen.protocol,
        gateway_id: seen.subject,
        zone: seen.zone,
    }
}

/// The rows of the plugins slice: each plugin of `shown`, in its order,
/// which is the order their host handed them to this replica's catalog
/// ([`StageRegistry::plugins_shown`]). They are the caller's limit of them
/// at most, and they stop short of [`PLUGINS_BYTES`] whatever a name
/// measures. Whether a bound left a plugin out comes with them. Models
/// name no plugin.
///
/// No lock is taken and no decision waits: a row is read off its plugin's
/// atomic counters ([`Shown`]).
///
/// [`StageRegistry::plugins_shown`]: crate::stages::registry::StageRegistry::plugins_shown
fn plugin_rows<'a>(
    asked: &SnapshotQuery,
    shown: impl Iterator<Item = (&'a str, Option<Shown>)>,
) -> (Vec<proto::PluginState>, bool) {
    let mut rows = Vec::new();
    let mut bytes = 0_usize;
    for (name, shown) in shown {
        if rows.len() == asked.rows.limit {
            return (rows, true);
        }
        let row = plugin_row(name, shown);
        bytes = bytes.saturating_add(message::encoded_len(11, &row));
        if bytes > PLUGINS_BYTES {
            return (rows, true);
        }
        rows.push(row);
    }
    (rows, false)
}

/// A plugin as the plugins slice tells it: its name in clear, and what it
/// shows an operator at the take. The digest is written as the spec's is,
/// and reads empty of a plugin that was handed no bytes. `state` is empty
/// and `state_truncated` false: this build asks a plugin for no dump. A
/// plugin that shows nothing is told by its name alone
/// ([`plugins::shown`](crate::plugins::shown)).
fn plugin_row(name: &str, shown: Option<Shown>) -> proto::PluginState {
    let shown = shown.unwrap_or_default();
    proto::PluginState {
        plugin: name.to_owned(),
        digest: shown
            .digest
            .map_or_else(String::new, |digest| digest.to_string()),
        instances: shown.instances,
        traps: shown.traps,
        budget_hits: shown.budget_hits,
        declines: shown.declines,
        breaker_open: shown.breaker_open,
        ..proto::PluginState::default()
    }
}

/// The workers that serve a model `asked` names, out of the rows one take
/// read: the leases told are the sides on them. A shared cut holds every
/// row, and a lone read told every row that serves one ([`read`]).
fn serving(asked: &SnapshotQuery, read: &Rows) -> FxHashSet<WorkerId> {
    match read {
        Rows::Shared(cut) => {
            let serving = cut.rows.iter().filter(|row| asked.rows.serves(row));
            serving.map(|row| row.id).collect()
        }
        Rows::Told(rows, _) => rows.iter().map(|row| row.id).collect(),
    }
}

/// The rows of the leases slice: the sides in flight on file, the longest
/// on file first. They are the caller's limit of them and [`LEASE_ROWS`]
/// at most, on the workers `told` where models are named. The rows stop
/// short of [`LEASES_BYTES`] too, whatever a name measures. Whether a
/// bound left a side out comes with them.
///
/// The files' turns are taken here, each alone, for one pass
/// ([`MemoryStore::longest_on_file`]). A take that asks the gateways too
/// takes them once more, for its counts ([`gateway_rows`]). The names are
/// read behind the last turn, once for each gateway among the rows
/// ([`gateway_name`]).
fn lease_rows(
    asked: &SnapshotQuery,
    told: Option<&FxHashSet<WorkerId>>,
    held: &Held<'_>,
    now: Instant,
) -> (Vec<proto::LeaseRow>, bool) {
    let most = asked.rows.limit.min(LEASE_ROWS);
    let (sides, mut cut) = held.store.longest_on_file(most, told);
    let mut rows = Vec::with_capacity(sides.len());
    let mut bytes = 0_usize;
    let mut names = FxHashMap::<GatewayId, String>::default();
    for side in &sides {
        let name = names
            .entry(side.gateway)
            .or_insert_with(|| gateway_name(side.gateway, held.gateways));
        let row = lease_row(side, name.clone(), now);
        bytes = bytes.saturating_add(message::encoded_len(8, &row));
        if bytes > LEASES_BYTES {
            cut = true;
            break;
        }
        rows.push(row);
    }
    (rows, cut)
}

/// The name the leases slice tells `gateway` by: the subject the presence
/// table holds, and its fingerprint where the table holds no row of it.
/// That form is no gateway's name, since a name holds no blank. One hold
/// of the table's lock.
fn gateway_name(gateway: GatewayId, gateways: &Gateways) -> String {
    gateways
        .subject(gateway)
        .unwrap_or_else(|| format!("fingerprint {:016x}", gateway.0))
}

/// A side in flight as the leases slice tells it at `now`, under its
/// gateway's name ([`gateway_name`]). The request is named by the
/// fingerprint of its id, the most significant byte first: the store keeps
/// no id in clear.
///
/// The age counts from the instant the side's lease was issued, a pair's
/// decode side from its prefill's. A side that waits for its dispatch
/// tells what is left of its dispatch deadline.
fn lease_row(side: &SideOnFile, gateway_id: String, now: Instant) -> proto::LeaseRow {
    let left = side.waits_until.map_or(Duration::ZERO, |deadline| {
        deadline.saturating_duration_since(now)
    });
    proto::LeaseRow {
        lease: Some(wire::lease(&side.lease, left)),
        gateway_id,
        request_id: side.request.to_be_bytes().to_vec(),
        worker_id: side.worker.0,
        dp_rank: u32::from(side.dp_rank),
        age_ms: wire::millis(now.saturating_duration_since(side.issued_at)),
        dispatched: side.waits_until.is_none(),
    }
}

/// What one take tells of the worker rows: the rows, their health, their
/// load samples, and whether a bound left a worker out.
type Told = (
    Vec<proto::WorkerRow>,
    Vec<proto::HealthRow>,
    Vec<proto::LoadSample>,
    bool,
);

/// The rows of the slices `asked` for, a worker at a time: its worker row,
/// its health row and its load sample, each where its slice is asked. A
/// controller page keeps one bound on their encoded bytes together. A
/// worker's parts are measured as one row, so every slice ends at the same
/// worker and the answer fits a frame. The vetoes are counted where the
/// health is asked, and never else.
///
/// A worker's object is read once for its health row and its sample, and
/// only where one of the two is asked. A row then takes the entries' lock
/// once, and both parts are of one object. A row whose object left has
/// neither.
fn rows(asked: &SnapshotQuery, read: Rows, held: &Held<'_>, now: Instant) -> Told {
    let vetoing = asked.health.then(|| held.store.vetoing(now));
    let (page, truncated) = snapshot::worker_rows_page_with(&asked.rows, read, now, |row| {
        let worker = asked.workers.then(|| wire::snapshot_row(&row, now));
        let parts = (asked.health || asked.loads).then(|| {
            held.objects.read_object(row.id, |object, dated| {
                let health = vetoing.as_ref().map(|vetoing| {
                    let vetoing = vetoing.get(&row.id).copied().unwrap_or(0);
                    let stood =
                        dated.map(|(status, since)| (status, now.saturating_duration_since(since)));
                    health_row(row.id, object, vetoing, stood)
                });
                let load = asked
                    .loads
                    .then(|| load_sample(row.id, object, held.loads, now));
                (health, load.flatten())
            })
        });
        let (health, load) = parts.flatten().unwrap_or_default();
        // Each part under its slice's field of the answer.
        let framed = worker
            .as_ref()
            .map_or(0, |told| message::encoded_len(4, told))
            + health
                .as_ref()
                .map_or(0, |told| message::encoded_len(5, told))
            + load
                .as_ref()
                .map_or(0, |told| message::encoded_len(6, told));
        ((worker, health, load), framed)
    });
    let mut told: Told = (Vec::new(), Vec::new(), Vec::new(), truncated);
    for (worker, health, load) in page {
        told.0.extend(worker);
        told.1.extend(health);
        told.2.extend(load);
    }
    told
}

/// The row of the health slice for the worker `id`. It holds what a
/// decision reads of its `object` now ([`records::object_stated`]) in the
/// contract's bits, and how many gateways hold a veto on the worker
/// (`vetoing`).
///
/// `probe_failures` is the object's own count of failed probes in a row,
/// the one its health loop keeps: no second count is kept here. A failed
/// probe steps it. A passed probe sets it to zero, and so do a connect
/// signal and a verdict. A replica that never probed the worker reads
/// zero.
///
/// The loop judges a ready worker and a not ready one by this count, so a
/// ready worker reads under its failure threshold. It judges a pending
/// worker by the count of all its probes, not by this run. A failed
/// worker's count grows until a probe passes.
///
/// `since_ms` is how long the worker's status has stood at this replica,
/// at least. `stood` is the status the holder read off the object, and
/// the time since it dated that status ([`Objects::read_object`]). It is
/// the status's age alone. A stall, an open breaker and an overload
/// verdict move no status, and the bits tell them with no time. The
/// holder dates a status behind its move, so the time is never longer
/// than the status stood.
///
/// The bits are read behind the holder's read of the status, and the
/// object can move between the two. The row tells the time only where
/// that status stands behind the bits too, and the bits are the ones it
/// states ([`stands`]). So it never tells one status's bits with the time
/// another stood. A row whose status is being moved, or moved under these
/// reads, reads zero.
///
/// A replica counts from its own write, or from its own lay of the
/// leader's word. So a new leader's time trails the old leader's write by
/// the log's lag. A replica restored from a snapshot counts every row
/// from the restore. The field's largest value stands for a longer time.
fn health_row(
    id: WorkerId,
    object: &dyn Worker,
    vetoing: u32,
    stood: Option<(ObjectStatus, Duration)>,
) -> proto::HealthRow {
    let (health, _) = records::object_stated(object);
    let stood = stood.and_then(|(status, stood)| stands(object, status, health).then_some(stood));
    let failed = object
        .runtime_state()
        .map_or(0, |state| state.consecutive_failures());
    proto::HealthRow {
        worker_id: id.0,
        health: view::health_bits(health),
        probe_failures: u32::try_from(failed).unwrap_or(u32::MAX),
        vetoing_gateways: vetoing,
        since_ms: stood.map_or(0, wire::millis),
        ..proto::HealthRow::default()
    }
}

/// Whether the time `status` has stood is a row's to tell beside `health`,
/// the bits read off `object` behind the holder's read of that status.
///
/// The object's status is read once more here, behind the bits, and it
/// must be `status` still. A move between the reads tells no time,
/// whatever bits the two statuses state.
///
/// The bits must be the ones `status` states: ready in the ready status
/// alone, and being drained in the draining one alone. They are another
/// status's where a move went there and back around their read, as a move
/// that is taken back does. The other bits move with no status.
fn stands(object: &dyn Worker, status: ObjectStatus, health: Health) -> bool {
    object.status() == status
        && health.healthy == (status == ObjectStatus::Ready)
        && health.draining == (status == ObjectStatus::Draining)
}

/// The sample of the loads slice for the worker `id`. It is the report of
/// its `object` as a decision's record states it ([`load_row`], under the
/// role the object's registration states): the report's ranks summed, aged
/// at `now` from the oldest rank's sample ([`oldest_sample`]). `None` where
/// the load monitor holds no report of the worker.
fn load_sample(
    id: WorkerId,
    object: &dyn Worker,
    loads: &LoadSnapshot,
    now: Instant,
) -> Option<proto::LoadSample> {
    let (report, sampled_at) = loads.report_or_kept(object.url())?;
    let role = records::stated_role(&object.metadata().spec);
    let sampled_at = oldest_sample(report, sampled_at);
    let load = load_row(report, role, now, sampled_at, SignalSource::Poll);
    Some(proto::LoadSample {
        worker_id: id.0,
        // One sample a worker, under no rank: the report's ranks summed.
        dp_rank: 0,
        load: Some(view::load(&load)),
        resident_counted: load.resident_counted,
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/snapshot/tests.rs"]
mod tests;
