//! The operators' snapshot: what this replica holds, a slice at a time; a standby refuses whole any
//! request that asks a slice of its leader's own state.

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
        view::{Health, Session, WorkerId},
    },
    load::load_row,
    plugins::{grpc::view, shared::Shown},
    service::proto::{self, snapshot_request::Slice},
    store::{memory::SideOnFile, GatewayId, MemoryStore},
    worker_host::{Members, Objects},
};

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

const PLAIN: &str =
    "plain_identifiers: identifiers in clear are an admin's to ask, and this build holds no role";

const NO_SOURCE: &str =
    "slices: SLICE_SPEC is not served by a controller started with no spec source";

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

/// No rule bounds a plugin's name, so the bound is of bytes.
const PLUGINS_BYTES: usize = snapshot::PAGE_BYTES / 16;

/// A key tells two rows at most, of 30 bytes at their largest, so a call's rows are under 8 KiB.
pub(crate) const SESSION_KEYS: usize = 128;

const fn leaders_own(slice: Slice) -> bool {
    matches!(
        slice,
        Slice::Health | Slice::Loads | Slice::Sessions | Slice::Leases | Slice::Gateways
    )
}

fn bit(slice: Slice) -> u32 {
    1 << i32::from(slice)
}

fn names(keep: impl Fn(Slice) -> bool) -> String {
    SLICES
        .into_iter()
        .filter(|slice| keep(*slice))
        .map(|slice| slice.as_str_name())
        .collect::<Vec<_>>()
        .join(", ")
}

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
    sessions: Vec<Session>,
    rows: WorkerRowsQuery,
}

pub(crate) struct Held<'a> {
    pub(crate) objects: &'a Objects<Members>,
    pub(crate) store: &'a MemoryStore,
    pub(crate) loads: &'a LoadSnapshot,
    pub(crate) gateways: &'a Gateways,
    pub(crate) streams: &'a Streams,
}

impl SnapshotQuery {
    fn leases_by_models(&self) -> bool {
        self.leases && !self.rows.models.is_empty()
    }

    pub(crate) fn sourced(&self, bound: bool) -> Result<(), Status> {
        if self.spec && !bound {
            return Err(Status::unimplemented(NO_SOURCE));
        }
        Ok(())
    }

    /// The match names every slice of the contract, so a slice the contract gains does not build
    /// here until it says how a request asks it.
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

    /// `None` where the request asks no slice of the leader's own state; the request is refused
    /// whole.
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

/// 0 is no session's value.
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

/// A copy holds the holder's turn for the rows and, inside it, the store's membership lock; no
/// decision takes either.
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

/// With both leases and gateways asked, each lease file's turn is taken twice, so a lease that ends
/// between the reads stands in one slice only.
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

/// Each key holds its shard's lock for one lookup that writes nothing; a decision there waits.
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

/// A holder handed no KV tables tells five zeros, the one empty answer not refused; never take a
/// lane's lock under the table's.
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

/// Locks are taken one at a time: the presence table's, the decide streams', then each lease file's
/// turn alone; rows are built under no lock.
fn gateway_rows(
    asked: &SnapshotQuery,
    held: &Held<'_>,
    now: Instant,
) -> (Vec<proto::GatewayRow>, bool) {
    let mut seen = held.gateways.seen(now);
    let streams = held.streams.held();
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

fn serving(asked: &SnapshotQuery, read: &Rows) -> FxHashSet<WorkerId> {
    match read {
        Rows::Shared(cut) => {
            let serving = cut.rows.iter().filter(|row| asked.rows.serves(row));
            serving.map(|row| row.id).collect()
        }
        Rows::Told(rows, _) => rows.iter().map(|row| row.id).collect(),
    }
}

/// Each call reads from the table's start in the table's order, which is no order of age: a side in
/// the part not read is not told.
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

fn gateway_name(gateway: GatewayId, gateways: &Gateways) -> String {
    gateways
        .subject(gateway)
        .unwrap_or_else(|| format!("fingerprint {:016x}", gateway.0))
}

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

type Told = (
    Vec<proto::WorkerRow>,
    Vec<proto::HealthRow>,
    Vec<proto::LoadSample>,
    bool,
);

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

/// The status, read again here behind the bits, must still be `status`; a move that went there and
/// back around their read leaves another status's bits.
fn stands(object: &dyn Worker, status: ObjectStatus, health: Health) -> bool {
    object.status() == status
        && health.healthy == (status == ObjectStatus::Ready)
        && health.draining == (status == ObjectStatus::Draining)
}

fn load_sample(
    id: WorkerId,
    object: &dyn Worker,
    loads: &LoadSnapshot,
    now: Instant,
) -> Option<proto::LoadSample> {
    let (report, sampled_at) = loads.report_or_kept(object.url())?;
    let role = records::stated_role(&object.metadata().spec);
    let load = load_row(report, role, now, sampled_at, report.source.into());
    Some(proto::LoadSample {
        worker_id: id.0,
        dp_rank: 0,
        load: Some(view::load(&load)),
        resident_counted: load.resident_counted,
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/snapshot/tests.rs"]
mod tests;
