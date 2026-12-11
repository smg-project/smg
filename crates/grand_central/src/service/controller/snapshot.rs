//! The operators' snapshot (`docs/design-controller.md`, "On main, call by call"): what this
//! replica holds, a slice at a time, under the header every snapshot carries. Nine slices: the
//! worker rows, their health and load reports ([`rows`]), the leases in flight ([`lease_rows`]),
//! the spec's status, the plugins ([`plugin_rows`]), the gateways ([`gateway_rows`]), the cache
//! index's summary ([`kv_summary`]) and where the session keys asked are pinned ([`session_rows`]).
//!
//! A request that names no slice asks for every one, the sessions slice by the keys it states
//! ([`asked`]). It is refused where one that names a refused slice is: by a controller with no spec
//! source, for the spec's status, and by a standby, for its leader's own state.
//!
//! A standby synced with its leader's log serves four slices: the worker rows and the spec's
//! status as the log told them, the plugins its own catalog was handed and its own tables'
//! summary. The other five are its leader's own state, which no entry of the log carries: a
//! request that names one is refused whole ([`SnapshotQuery::refused_by_a_standby`]).
//!
//! The answer is redacted ([`snapshot`]). Identifiers in clear are an admin's to ask and this
//! build holds no role, so that request is refused by its name, never answered redacted in
//! silence. Each slice's rows are bounded by the caller's `limit` and, but for the session rows,
//! by bytes, so the answer fits a frame; `truncated` says a bound left a row out. No standby is
//! restored from the answer: redacted, and cut where a bound bit, it names no place of the log.
//!
//! One snapshot is taken at a time, off the runtime's workers ([`in_turn`]). The rows come by
//! one of three roads ([`read`]).
//!
//! # Invariants
//! - A slice this replica cannot tell is refused by its name, never answered empty: an empty
//!   slice reads as a controller that holds nothing of the kind.
//! - The worker rows come in the order of their registration keys, so a cut answer names the
//!   same rows at each call while the rows stand.
//! - A copy of every row is held only while a reader can share it ([`Readers::snapshot`]).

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
    load::load_row,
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

/// The lease rows one answer holds at most, whatever is asked: a row measures 346 bytes at its
/// largest (a 253-byte gateway name), so 3,000 rows are under [`LEASES_BYTES`].
const LEASE_ROWS: usize = 3_000;

/// The lease rows' bytes at most, half a page's: a page of worker rows with their health and
/// loads, the leases and the spec's status together stay under a frame's 4 MiB.
const LEASES_BYTES: usize = snapshot::PAGE_BYTES / 2;

/// The gateway rows' bytes at most, a quarter page's (512 KiB): with a 2 MiB page, 1 MiB of leases
/// and 128 KiB of plugins, 384 KiB of a 4 MiB frame is left for the rest and one row past a page.
const GATEWAYS_BYTES: usize = snapshot::PAGE_BYTES / 4;

/// The plugin rows' bytes at most, a sixteenth page's (128 KiB: 720 rows of 63-byte names fit).
/// No rule bounds a plugin's name, so the bound is of bytes and cuts whatever a name measures.
const PLUGINS_BYTES: usize = snapshot::PAGE_BYTES / 16;

/// The session keys one call asks at most: a key tells two rows at most, of 30 bytes at their
/// largest, so the rows of a call are under 8 KiB.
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
/// where a caller leaves while it waits. A watch's open and a standby's base copy take no turn.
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
    /// The keys asked of the sessions slice, each once and in the request's order; none where
    /// the slice is not asked ([`session_keys`]).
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

/// The keys `stated` ask of the sessions slice, each once and in their order, or the refusal by
/// the field's name: the caller's error. `sliced` says whether the request asks the slice. The
/// slice named with no key is refused, and so are keys stated beside other slices' names: no other
/// slice reads them, and an answer with no session row would read as a controller that holds no
/// pin. A call asks [`SESSION_KEYS`] keys at most, and 0 is no session's value.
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

/// The rows of one take, by the cheapest road that keeps calls that come together at one copy a
/// write ([`Readers::cut`]):
/// - a cut kept at the log's last watched write, shared with no copy;
/// - where another call is let in, a watch is open, or the call has no limit and no models: a cut
///   of every row, kept, and shared by each read that starts there;
/// - else the rows the call may tell, kept nowhere ([`Objects::rows_serving`]): its limit's worth,
///   or with no limit where the leases are asked by models, for their workers ([`serving`]).
///
/// A copy holds the holder's turn for the rows (a registration write, a standby's applier and a
/// door's read of a row wait there), and inside it the store's membership lock for the log's
/// place and one status a row. No decision takes either.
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

/// The snapshot `asked` for, as this replica holds it at `now` under `term`: the header, then
/// each slice asked. `read` is called once where the worker rows, their health or their loads
/// are asked, or the leases by models, and never else: the slices tell of one read. The leases
/// are read after `read` and ahead of [`rows`]; the gateways, sessions, plugins and cache index
/// read no worker row.
///
/// The handler refuses the spec slice of a controller with no spec source ahead of the turn
/// ([`SnapshotQuery::sourced`]); the take keeps its own read of the source, before a row is
/// copied, and the header's generation is that read's where the spec slice is told.
/// With both the leases and the gateways asked, each lease file's turn is taken twice, never both
/// at once: a lease that ends between the two reads stands in one slice and not in the other.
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

/// The sessions slice: one row for each pin a decision at `now` finds for a key asked, preferred
/// worker first, in the keys' order and whatever models are asked; a key with no pin tells none.
/// The caller's limit cuts the rows (the bool says so); with no key asked, no lock is taken. Each
/// key holds its shard's lock for one lookup that writes nothing, no renewal, entry or sweep
/// ([`pins_and_idle_at`](crate::engine::SessionTable::pins_and_idle_at)); a decision there waits.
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
        let told = |key: &Session| table.pins_and_idle_at(*key, at).map(|told| (*key, told));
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

/// A pin of the session `key` on the worker `pin`: `idle_micros` is the time since a decision last
/// read the key. The rank is the worker's row's, read off the holder's entries under their shared
/// lock after the last lookup, and 0 where the worker left (a pin stands for a time behind it).
/// The model reads empty: the table keeps the session's value alone.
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

/// The cache index's summary of the models asked, every index where none is asked: five counts
/// and no row, so no bound cuts it and it never says `truncated`. A holder that was handed no KV
/// tables tells five zeros, as an index that holds nothing does: the one empty answer not refused,
/// since the stock controller always hands its holder the tables. The locks are
/// `KvTables::summary`'s: never a lane's lock under the table's.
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

/// The gateways slice: each gateway the presence table holds at `now` (current or in its grace
/// period), by its name bytewise, whatever models are asked. The caller's limit and
/// [`GATEWAYS_BYTES`] cut the rows, and the bool says so. A row's `leases` sums the counts the
/// lease files keep, a pair's lease counting once: no lease is read and no count cuts the answer.
///
/// # Invariants
/// - Locks one at a time: the presence table's for a copy of its rows' plain fields
///   ([`Gateways::seen`]), then the open decide streams' ([`Streams::held`]).
/// - Then each lease file's turn alone, for the counts of the gateways the limit keeps
///   ([`MemoryStore::in_flight_by_gateway`]); no turn where it keeps none.
/// - The rows are ordered, built and measured under no lock. No decision of a placed stream takes
///   the presence table's lock or the streams' lock.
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

/// A gateway as the gateways slice tells it at `now`: its name in clear, the generation its latest
/// session last accepted, the decide streams it holds open here, and its latest `Hello`'s zone and
/// protocol. Its idle time counts from the end of its last session and reads zero while one is
/// current. `leases` is the store's count of its leases with a side in flight.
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

/// The plugins slice: each plugin of `shown`, in the order their host handed them to this
/// replica's catalog ([`plugins_shown`](crate::stages::registry::StageRegistry::plugins_shown)),
/// whatever models are asked. The caller's limit and [`PLUGINS_BYTES`] cut the rows, and the bool
/// says so. No lock is taken and no decision waits: a row is read off atomic counters ([`Shown`]).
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

/// A plugin as the plugins slice tells it: its name in clear, and what it shows an operator at the
/// take. The digest is written as the spec's is, and reads empty of a plugin handed no bytes.
/// `state` is empty and `state_truncated` false: this build asks a plugin for no dump. A plugin
/// that shows nothing is told by its name alone ([`plugins::shown`](crate::plugins::shown)).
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

/// The leases slice: a row for each side issued or dispatched (a pair's lease is two rows of one
/// id), the longest on file first, on the workers `told` where models are named. The caller's
/// limit, [`LEASE_ROWS`] and [`LEASES_BYTES`] cut the rows, and the bool says so. The gateways'
/// names are read after the last file's turn, one lookup each ([`gateway_name`]).
///
/// # Invariants
/// - Each file's turn is held alone, for one bounded pass ([`MemoryStore::longest_on_file`]): that
///   file's deciding thread waits at its next issue, as does a session's frame applied in place.
/// - A file past the bound of a pass is read that far, and the answer says `truncated`.
/// - Each call reads from the table's start, in the table's order, which is no order of age:
///   a side in the part not read is not told, however long it waits.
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

/// A side in flight as the leases slice tells it at `now`. The request is named by the fingerprint
/// of its id, most significant byte first: the store keeps no id in clear. The age counts from the
/// instant the side's lease was issued, a pair's decode side from its prefill's. A side that waits
/// for its dispatch tells what is left of its dispatch deadline.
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

/// The worker rows, their health and their load samples, a worker at a time, each where its slice
/// is asked: the same workers, order and limit for all three. A worker's parts are measured as one
/// row against one page's bytes, so every slice ends at the same worker and the answer fits a
/// frame. The vetoes are counted where the health is asked, and never else.
///
/// # Invariants
/// - A worker's object is read once for both its health row and its sample, only where one is
///   asked, in one hold of the holder's entries' shared lock: both parts are of one object.
/// - A row whose object left since the rows were read has neither: a worker row with no health
///   row means that, and never a cut. A worker the load monitor holds no report of has no sample.
/// - The vetoes are counted in one hold of the store's health lock, under no other
///   ([`MemoryStore::vetoing`]): a session's veto frame waits there, and no decision takes it.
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

/// The health row of the worker `id`: what a decision reads of its `object` now
/// ([`records::object_stated`]) in the contract's bits, and `vetoing`, how many gateways hold a
/// veto on it. `probe_failures` is the object's own count of failed probes in a row, zero where
/// this replica never probed it; the worker rows keep the status the log told.
///
/// # Invariants
/// - `since_ms` is how long the status in `stood` has stood here, at least: the holder dates a
///   status behind its move ([`Objects::read_object`]). Bits that move no status get no time.
/// - The time is told only where [`stands`] holds; a status being moved, or moved under these
///   reads, reads zero, so one status's bits never carry the time another stood.
/// - A replica counts from its own write or its own apply of the leader's: a new leader trails the
///   old one's write by the log's lag; one restored from a snapshot counts from the restore.
/// - The field's largest value stands for a longer time.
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

/// Whether the time `status` has stood is a row's to tell beside `health`, the bits read off
/// `object` behind the holder's read of that status. The status, read again here behind the bits,
/// must still be `status`, and the bits must be the ones it states: ready in the ready status
/// alone, draining in the draining one alone. They are another status's where a move went there
/// and back around their read, as a move that is taken back does.
fn stands(object: &dyn Worker, status: ObjectStatus, health: Health) -> bool {
    object.status() == status
        && health.healthy == (status == ObjectStatus::Ready)
        && health.draining == (status == ObjectStatus::Draining)
}

/// The sample of the loads slice for the worker `id`. It is the report of
/// its `object` as a decision's record states it ([`load_row`], under the
/// role the object's registration states): the report's ranks summed, aged
/// at `now`. `None` where the load monitor holds no report of the worker.
fn load_sample(
    id: WorkerId,
    object: &dyn Worker,
    loads: &LoadSnapshot,
    now: Instant,
) -> Option<proto::LoadSample> {
    let (report, sampled_at) = loads.report_or_kept(object.url())?;
    let role = records::stated_role(&object.metadata().spec);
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
