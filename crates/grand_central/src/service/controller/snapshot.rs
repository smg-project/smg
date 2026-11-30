//! The operators' snapshot (design 5.1 and 8): the control scope's read of
//! what this replica holds, a slice at a time, under the header every
//! snapshot carries. This build serves four slices: the worker rows, their
//! health, their load reports, and the spec's status.
//!
//! **A slice asked for and not served is refused by its name, never
//! answered empty.** An empty slice reads as a controller that holds
//! nothing of the kind. A request that names no slice asks for every one,
//! so it is refused too until every slice is served.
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
//! health row means that, and never a cut. A health row's `probe_failures`
//! and `since_ms` are not told: both read zero.
//!
//! **One page's bytes bound a worker's parts together** ([`rows`]): its
//! worker row, its health row and its sample are measured as one row, so
//! the answer fits a frame whatever slices are asked, and every slice asked
//! ends at the same worker.
//!
//! The two slices are this replica's own state since it took the lead: its
//! load monitor's reports, the vetoes its sessions told, its engine's
//! verdicts. None of it is the log's. The day a standby serves the worker
//! rows, these two slices do not ride along.
//!
//! The rows come by one of three roads ([`read`]). A cut kept at the log's
//! last watched write is shared with no copy, as a watch's start shares it
//! ([`Feed::rows_at_head`](super::watch_workers::Feed::rows_at_head)).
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
//! The health and the loads slices take two more, each alone and neither
//! under another. The store's health lock is held for one pass over the
//! standing vetoes: a session's veto frame waits there, and no decision
//! takes that lock. The holder's entries are read under their lock, shared,
//! for one object at a time: a row's writer waits for one object's read,
//! and the readers of the entries, a list's columns among them, share it.
//! **One snapshot is taken at a time, off the runtime's workers**
//! ([`in_turn`]): one operator's copy is made at a time, and the take itself
//! holds no thread a stream of the listener runs on. A watch's open and a
//! standby's base copy by themselves, in no turn.
//!
//! No standby is restored from the answer: redacted, and cut where a bound
//! bit, it names no place of the log.

use std::{sync::Arc, time::Instant};

use prost::encoding::message;
use smg_worker::load::state::LoadSnapshot;
use tonic::Status;

use super::{generations::Generations, watch_workers::Readers, wire};
use crate::{
    document::operator::snapshot::{self, Rows, WorkerRowsQuery},
    engine::{records, view::SignalSource},
    load::load_row,
    plugins::grpc::view,
    service::proto::{self, snapshot_request::Slice},
    store::{MemoryStore, WorkerRow},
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

/// Whether this build serves `slice`: the worker rows, their health, their
/// load reports and the spec's status.
const fn served(slice: Slice) -> bool {
    matches!(
        slice,
        Slice::Workers | Slice::Health | Slice::Loads | Slice::Spec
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
    spec: bool,
    rows: WorkerRowsQuery,
}

/// What the health and the loads slices read beside the rows: the worker
/// objects, the store's standing vetoes and the load monitor's reports.
pub(crate) struct Held<'a> {
    pub(crate) objects: &'a Objects<Members>,
    pub(crate) store: &'a MemoryStore,
    pub(crate) loads: &'a LoadSnapshot,
}

impl SnapshotQuery {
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
}

/// What `request` asks for, or the refusal of a field by its name, the
/// fields in the contract's order. A number that names no slice is the
/// caller's error. A slice this build does not serve, and identifiers in
/// clear, are this build's: `UNIMPLEMENTED`. The models are held to a
/// watch's bounds: the list is read at each row.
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
    let every = request.slices.is_empty();
    if every {
        named = SLICES.into_iter().fold(0, |set, slice| set | bit(slice));
    }
    let unserved = names(|slice| named & bit(slice) != 0 && !served(slice));
    if !unserved.is_empty() {
        let none = if every {
            "none named is every slice, and "
        } else {
            ""
        };
        return Err(Status::unimplemented(format!(
            "slices: {none}this build does not serve {unserved}: it serves {}",
            names(served)
        )));
    }
    if let Some(why) = WorkerRowsQuery::refused(&request.models) {
        return Err(Status::invalid_argument(format!("models: {why}")));
    }
    if request.plain_identifiers {
        return Err(Status::unimplemented(PLAIN));
    }
    Ok(SnapshotQuery {
        workers: named & bit(Slice::Workers) != 0,
        health: named & bit(Slice::Health) != 0,
        loads: named & bit(Slice::Loads) != 0,
        spec: named & bit(Slice::Spec) != 0,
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
/// holder cuts it.
pub(crate) fn read(
    asked: &SnapshotQuery,
    readers: &Readers,
    (objects, store): (&Objects<Members>, &MemoryStore),
) -> Rows {
    let every = asked.rows.limit == usize::MAX && asked.rows.models.is_empty();
    if let Some(cut) = readers.cut(every, objects, store) {
        return Rows::Shared(cut);
    }
    let (rows, serving) = objects.rows_serving(store, &asked.rows.models, asked.rows.limit);
    Rows::Told(rows, serving)
}

/// The snapshot `asked` for, as this replica holds it at `now` under
/// `term`: the header, then each slice asked. The rows are `read`'s, which
/// is called once where the worker rows, their health or their loads are
/// asked and never else: the three slices tell of one read. The spec slice
/// of a controller with no spec source is refused ahead of the turn
/// ([`SnapshotQuery::sourced`]), and the take keeps its own read of the source,
/// before a row is copied. The header's generation is the spec slice's own
/// where that slice is told: one read. The answer names no place of the
/// log, no id table and no document: it is no base a standby starts from.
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
    let (workers, health, loads, truncated) = if asked.workers || asked.health || asked.loads {
        rows(asked, read(), held, now)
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
        spec,
        truncated,
        ..proto::Snapshot::default()
    })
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
/// controller page keeps one bound on their encoded bytes together: a
/// worker's parts are measured as one row, so every slice ends at the same
/// worker and the answer fits a frame. The vetoes are counted where the
/// health is asked, and never else.
fn rows(asked: &SnapshotQuery, read: Rows, held: &Held<'_>, now: Instant) -> Told {
    let vetoing = asked.health.then(|| held.store.vetoing(now));
    let (page, truncated) = snapshot::worker_rows_page_with(&asked.rows, read, now, |row| {
        let worker = asked.workers.then(|| wire::snapshot_row(&row, now));
        let health = vetoing.as_ref().and_then(|vetoing| {
            let vetoing = vetoing.get(&row.id).copied().unwrap_or(0);
            health_row(&row, held.objects, vetoing)
        });
        let load = asked.loads.then(|| load_sample(&row, held, now)).flatten();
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

/// A worker row's row of the health slice: what a decision reads of its
/// worker object now ([`records::object_stated`]) in the contract's bits,
/// and how many gateways hold a veto on the worker (`vetoing`). `None`
/// where no object stands for the row. `probe_failures` and `since_ms` are
/// not told: both read zero.
fn health_row(
    row: &WorkerRow,
    objects: &Objects<Members>,
    vetoing: u32,
) -> Option<proto::HealthRow> {
    let (health, _) = objects.read_object(row.id, records::object_stated)?;
    Some(proto::HealthRow {
        worker_id: row.id.0,
        health: view::health_bits(health),
        vetoing_gateways: vetoing,
        ..proto::HealthRow::default()
    })
}

/// A worker row's sample of the loads slice: its worker's report as a
/// decision's record states it ([`load_row`], under the role the object's
/// registration states): the report's ranks summed, aged at `now`. `None`
/// where the load monitor holds no report of the worker, and where no
/// object stands for the row.
fn load_sample(row: &WorkerRow, held: &Held<'_>, now: Instant) -> Option<proto::LoadSample> {
    let read = held.objects.read_object(row.id, |worker| {
        let (report, sampled_at) = held.loads.report_or_kept(worker.url())?;
        let role = records::stated_role(&worker.metadata().spec);
        Some(load_row(report, role, now, sampled_at, SignalSource::Poll))
    });
    let load = read.flatten()?;
    Some(proto::LoadSample {
        worker_id: row.id.0,
        // One sample a worker, under no rank: the report's ranks summed.
        dp_rank: 0,
        load: Some(view::load(&load)),
        resident_counted: load.resident_counted,
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/snapshot/tests.rs"]
mod tests;
