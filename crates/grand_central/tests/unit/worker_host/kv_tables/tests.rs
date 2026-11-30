//! The index's cases: a lane's life with its row, and a lane's admission
//! held to the `kv-index` crate's reference index over streams with
//! holes, clears, restarts, gaps and snapshots.

use std::{collections::BTreeMap, ops::Deref, sync::Arc};

use kv_index::{chain_prefix_hash, ApplyError, ContentHash, GroupKind, ReferenceIndexer};
use rustc_hash::FxHashMap;
use smg_worker::kv_events::port::{
    BatchFacts, BatchOutcome, KvCursor, ResyncReason, SnapshotChunk,
};

use super::{
    admitted as by_cursor, indexed_under, Blocks, ChainBlockMap, KvTables, LaneWriter, ModelIndex,
    SequenceHash, StoredBlock, INDEX_WORKERS,
};
use crate::{
    engine::view::WorkerId,
    store::{MembershipChange, MemoryStore, Signals, WorkerFacts},
    worker_host::kv_cursor::{RankCursor, GAP_CLEAR_THRESHOLD},
};

const MODEL: &str = "m";

impl KvTables {
    /// How many rows hold a lane, for the cases: the rows that ask for
    /// events less these are the rows an index had no place for.
    pub(in crate::worker_host) fn lanes(&self) -> usize {
        self.table.lock().lanes.len()
    }

    /// Whether the row of `id` holds a lane at `rank`, for the cases.
    pub(in crate::worker_host) fn holds_lane(&self, id: WorkerId, rank: u16) -> bool {
        self.lane(id, Some(rank)).is_some()
    }

    /// The rows holding a prefix of the request's blocks in `model`'s
    /// index, each with the leading blocks it holds, by id: every holder
    /// listed, for the cases.
    pub(crate) fn overlaps(&self, model: &str, hashes: &[u64]) -> Vec<(WorkerId, u32)> {
        let (index, rows) = {
            let table = self.table.lock();
            let Some(ModelIndex { index, .. }) = table.indexes.get(model) else {
                return Vec::new();
            };
            let rows: FxHashMap<u32, WorkerId> = table
                .lanes
                .iter()
                .filter(|(_, entry)| &*entry.model == model)
                .filter_map(|(id, entry)| Some((entry.lane.lock().held.as_ref()?.worker, *id)))
                .collect();
            (Arc::clone(index), rows)
        };
        let mut held = Vec::new();
        index.chain.score_into(
            hashes,
            |hash| *hash,
            false,
            |worker, blocks| {
                if let Some(id) = rows.get(&worker) {
                    held.push((*id, blocks));
                }
            },
        );
        held.sort_unstable();
        held
    }

    /// How many models hold an index.
    fn indexes(&self) -> usize {
        self.table.lock().indexes.len()
    }

    /// Blocks `model`'s index holds across its workers (a block two hold
    /// counts twice).
    fn held_blocks(&self, model: &str) -> usize {
        let table = self.table.lock();
        table
            .indexes
            .get(model)
            .map_or(0, |held| held.index.chain.current_size())
    }

    /// Run `body` with the table's lock held, for the adapter's cases: a
    /// call that takes the lock waits until `body` ends.
    pub(in crate::worker_host) fn locked<T>(&self, body: impl FnOnce() -> T) -> T {
        let _table = self.table.lock();
        body()
    }
}

/// A store's rows with the KV tables beside them, as a holder of worker
/// objects keeps the two: what a membership write changes is stated to the
/// tables in the same step. A case writes its rows and its batches through
/// this one value, and reads the store's rows through it.
struct Kept {
    store: MemoryStore,
    tables: KvTables,
}

impl Deref for Kept {
    type Target = MemoryStore;

    fn deref(&self) -> &MemoryStore {
        &self.store
    }
}

impl Kept {
    fn new() -> Self {
        Self {
            store: MemoryStore::new(),
            tables: KvTables::default(),
        }
    }

    /// State `change` to the tables as the holder states it: a row that
    /// arrived or changed its facts is a member, a row that left is
    /// forgotten.
    fn said(&self, change: MembershipChange) -> MembershipChange {
        let member = |id: WorkerId| {
            if let Some(row) = self.store.row(id) {
                self.tables.member(&row);
            }
        };
        match change {
            MembershipChange::Registered { id }
            | MembershipChange::Relabelled { id }
            | MembershipChange::Resized { id } => member(id),
            MembershipChange::Replaced { old, new } => {
                self.tables.forget(old);
                member(new);
            }
            MembershipChange::Removed { id } => self.tables.forget(id),
            MembershipChange::StatusChanged { .. } => {}
        }
        change
    }

    fn upsert(&self, facts: WorkerFacts) -> MembershipChange {
        self.said(self.store.upsert(facts))
    }

    fn remove(&self, id: WorkerId, revision: u64) -> Option<MembershipChange> {
        let change = self.store.remove(id, revision)?;
        Some(self.said(change))
    }

    /// The tables, for a case that reads them whole.
    fn kv(&self) -> &KvTables {
        &self.tables
    }

    fn admit_through(
        &self,
        id: WorkerId,
        rank: u16,
        facts: BatchFacts,
        body: &mut dyn FnMut(&mut LaneWriter<'_>),
    ) -> BatchOutcome {
        self.tables.admit_through(id, rank, facts, body)
    }

    fn reconnected(&self, id: WorkerId) {
        self.tables.reconnected(id);
    }

    fn resync(&self, id: WorkerId, rank: Option<u16>, reason: ResyncReason) {
        self.tables.resync(id, rank, reason);
    }

    fn cursor(&self, id: WorkerId, rank: u16) -> Option<KvCursor> {
        self.tables.cursor(id, rank)
    }

    fn removed(&self, id: WorkerId) {
        self.tables.removed(id);
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.tables.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.tables.set_block_size(model, size);
    }

    fn resyncs(&self, reason: ResyncReason) -> u64 {
        self.tables.resyncs(reason)
    }

    fn indexed_blocks(&self, id: WorkerId, rank: u16) -> usize {
        self.tables.indexed_blocks(id, rank)
    }

    /// Rows that ask for events and hold no lane. Each was stated while
    /// its model's index stood at its ceiling ([`INDEX_WORKERS`]): it holds
    /// nothing in the index until one of its own later writes finds a
    /// place.
    fn unindexed_rows(&self) -> usize {
        let (_, rows) = self.store.all_rows();
        let asking = rows
            .iter()
            .filter(|row| indexed_under(row).is_some())
            .count();
        asking.saturating_sub(self.tables.lanes())
    }
}

/// The facts of a row whose signals ask for events.
fn publisher(key: &str, models: &[&str]) -> WorkerFacts {
    WorkerFacts {
        key: key.to_string(),
        engine: key.to_string(),
        incarnation: 1,
        models: models.iter().map(ToString::to_string).collect(),
        dp_size: 1,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    }
}

fn admitted(store: &Kept, key: &str) -> WorkerId {
    let id = store.upsert(publisher(key, &[MODEL])).id();
    // The build this registration owes, asked: the cases read the row at
    // once.
    store.publish_now();
    id
}

/// The facts of the row of `engine` at `rank` of `ranks`.
fn ranked(engine: &str, rank: u16, ranks: u16) -> WorkerFacts {
    WorkerFacts {
        key: format!("{engine}/{rank}"),
        dp_rank: rank,
        dp_size: ranks,
        ..publisher(engine, &[MODEL])
    }
}

/// The blocks of `contents` as an engine names a chain: a block's hash is a
/// hash of its parent's hash and its own content.
fn chain(contents: &[u64]) -> Vec<StoredBlock> {
    let mut blocks: Vec<StoredBlock> = Vec::with_capacity(contents.len());
    for &content in contents {
        let seq_hash = match blocks.last() {
            Some(parent) => chain_prefix_hash(parent.seq_hash, ContentHash(content)),
            None => SequenceHash(content),
        };
        blocks.push(StoredBlock {
            seq_hash,
            content_hash: ContentHash(content),
        });
    }
    blocks
}

/// One event of a batch as the cases write it.
#[derive(Clone, Debug)]
enum Event {
    /// Blocks stored in order after `parent`, the engine's hash of the block
    /// before the first; `None` starts a chain.
    Stored {
        parent: Option<SequenceHash>,
        blocks: Vec<StoredBlock>,
    },
    /// Blocks evicted, by the engine's hashes.
    Removed(Vec<SequenceHash>),
    /// The engine emptied its cache.
    Cleared,
}

/// One worker's blocks as a batch's events write them: a lent lane over its
/// map, or a worker of the reference index.
trait Written {
    fn stored(
        &mut self,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
    ) -> Result<(), ApplyError>;
    fn removed(&mut self, hashes: &[SequenceHash]);
    fn cleared(&mut self);
}

/// A lent lane's writes over its map, which the body took for the batch.
struct Writes<'a, 'w> {
    writer: &'a LaneWriter<'w>,
    map: &'a mut ChainBlockMap,
}

impl Written for Writes<'_, '_> {
    fn stored(
        &mut self,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
    ) -> Result<(), ApplyError> {
        self.writer.stored(blocks, parent, self.map)
    }

    fn removed(&mut self, hashes: &[SequenceHash]) {
        self.writer.removed(hashes, self.map);
    }

    fn cleared(&mut self) {
        self.writer.cleared(self.map);
    }
}

/// Writes `events` in their order and counts the stores that came under a
/// parent the worker does not hold. Such a store starts a chain of its own,
/// as an engine's first stores behind lost history do.
fn write(blocks: &mut impl Written, events: &[Event]) -> u64 {
    let mut parentless = 0;
    for event in events {
        match event {
            Event::Stored {
                parent,
                blocks: new,
            } => {
                let mut placed = blocks.stored(new, *parent);
                if matches!(
                    placed,
                    Err(ApplyError::WorkerNotTracked | ApplyError::ParentBlockNotFound)
                ) && parent.is_some()
                {
                    parentless += 1;
                    placed = blocks.stored(new, None);
                }
                let _ = placed;
            }
            Event::Removed(hashes) => blocks.removed(hashes),
            Event::Cleared => blocks.cleared(),
        }
    }
    parentless
}

/// A batch's header as a collector says it: a clear that stands among
/// `events` is said in the header.
fn header(facts: BatchFacts, events: &[Event]) -> BatchFacts {
    let clears = facts.clears || events.iter().any(|e| matches!(e, Event::Cleared));
    BatchFacts { clears, ..facts }
}

/// The cases' way to a row's lane: one batch of the cases' events through
/// the lent way in.
trait Drive {
    /// The cursor reads the batch's [`header`]. An admitted batch's body
    /// writes the events over the lane's map, taken for the batch and put
    /// back.
    fn drive(&self, id: WorkerId, rank: u16, facts: BatchFacts, events: &[Event]) -> BatchOutcome;
}

impl Drive for Kept {
    fn drive(&self, id: WorkerId, rank: u16, facts: BatchFacts, events: &[Event]) -> BatchOutcome {
        self.admit_through(id, rank, header(facts, events), &mut |writer| {
            let mut map = std::mem::take(writer.map());
            write(
                &mut Writes {
                    writer,
                    map: &mut map,
                },
                events,
            );
            *writer.map() = map;
        })
    }
}

fn stored(parent: Option<SequenceHash>, blocks: &[StoredBlock]) -> Vec<Event> {
    vec![Event::Stored {
        parent,
        blocks: blocks.to_vec(),
    }]
}

fn batch(sequence: u64) -> BatchFacts {
    BatchFacts {
        sequence,
        ..BatchFacts::default()
    }
}

/// The rows holding a prefix of `request` in `model`'s index.
fn held(store: &Kept, model: &str, request: &[u64]) -> BTreeMap<WorkerId, u32> {
    store.kv().overlaps(model, request).into_iter().collect()
}

#[test]
fn a_members_blocks_reach_its_models_index_and_a_removal_leaves_a_hole() {
    let store = Kept::new();
    let (a, b) = (admitted(&store, "a"), admitted(&store, "b"));
    let long = chain(&[1, 2, 3, 4]);
    let fork = chain(&[1, 2, 9]);
    assert_eq!(
        store.drive(a, 0, batch(1), &stored(None, &long)),
        BatchOutcome::Applied
    );
    assert_eq!(
        store.drive(b, 0, batch(1), &stored(None, &fork)),
        BatchOutcome::Applied
    );
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3, 4]),
        BTreeMap::from([(a, 4), (b, 2)])
    );
    assert_eq!(
        held(&store, MODEL, &[1, 2, 9]),
        BTreeMap::from([(a, 2), (b, 3)])
    );
    assert_eq!(
        held(&store, MODEL, &[7]),
        BTreeMap::new(),
        "nobody holds it"
    );
    assert_eq!(
        (store.indexed_blocks(a, 0), store.indexed_blocks(b, 0)),
        (4, 3)
    );
    // The third block goes: the fourth stays held and stops counting.
    let evicted = vec![Event::Removed(vec![long[2].seq_hash])];
    assert_eq!(store.drive(a, 0, batch(2), &evicted), BatchOutcome::Applied);
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3, 4]),
        BTreeMap::from([(a, 2), (b, 2)])
    );
    assert_eq!(store.indexed_blocks(a, 0), 3);
    // Stored again under its parent, the chain is whole again.
    let again = stored(Some(long[1].seq_hash), &long[2..3]);
    assert_eq!(store.drive(a, 0, batch(3), &again), BatchOutcome::Applied);
    assert_eq!(held(&store, MODEL, &[1, 2, 3, 4])[&a], 4);
}

#[test]
fn a_row_leaves_with_its_blocks_and_its_successor_starts_empty() {
    let store = Kept::new();
    let (a, b) = (admitted(&store, "a"), admitted(&store, "b"));
    let blocks = chain(&[1, 2, 3]);
    store.drive(a, 0, batch(1), &stored(None, &blocks));
    store.drive(b, 0, batch(1), &stored(None, &blocks[..1]));
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3]),
        BTreeMap::from([(a, 3), (b, 1)])
    );
    // A new incarnation under the key: the old id's blocks leave with it,
    // and the model's other row keeps its own.
    let successor = store
        .upsert(WorkerFacts {
            incarnation: 2,
            ..publisher("a", &[MODEL])
        })
        .id();
    assert_ne!(successor, a);
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(b, 1)]));
    assert_eq!(
        store.kv().held_blocks(MODEL),
        1,
        "the old id's blocks left the index"
    );
    assert_eq!(
        store.drive(a, 0, batch(2), &stored(None, &blocks)),
        BatchOutcome::Skipped,
        "a late batch of the old incarnation writes nothing"
    );
    assert_eq!(
        store.cursor(successor, 0),
        None,
        "the successor was not heard yet"
    );
    store.drive(successor, 0, batch(7), &stored(None, &blocks[..2]));
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3]),
        BTreeMap::from([(successor, 2), (b, 1)])
    );
    // The row removed: its blocks go. The model's index stays while a row
    // writes it and goes with the last.
    let remove = |id| {
        let revision = store.row(id).expect("the row").revision;
        store.remove(id, revision).expect("removed");
    };
    remove(successor);
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(b, 1)]));
    assert_eq!(store.indexed_blocks(successor, 0), 0);
    assert_eq!(store.kv().indexes(), 1);
    assert_eq!(
        store.drive(successor, 0, batch(8), &stored(None, &blocks)),
        BatchOutcome::Skipped
    );
    remove(b);
    assert_eq!(store.kv().indexes(), 0);
}

#[test]
fn a_row_is_indexed_under_its_first_model_at_its_own_rank_when_it_asks_for_events() {
    let store = Kept::new();
    let blocks = chain(&[1, 2]);
    // No row: nothing is heard and nothing is written.
    let stranger = WorkerId(9);
    assert_eq!(
        store.drive(stranger, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Skipped
    );
    assert_eq!(store.cursor(stranger, 0), None);
    // A row whose signals ask for no events, and one that names no model.
    let quiet = store
        .upsert(WorkerFacts {
            signals: Signals::default(),
            ..publisher("quiet", &[MODEL])
        })
        .id();
    let nameless = store.upsert(publisher("nameless", &[])).id();
    for id in [quiet, nameless] {
        assert_eq!(
            store.drive(id, 0, batch(1), &stored(None, &blocks)),
            BatchOutcome::Skipped
        );
    }
    assert_eq!(store.kv().indexes(), 0);
    assert_eq!(store.unindexed_rows(), 0, "neither asks for a lane");
    // Two names: the first holds the blocks.
    let two = store.upsert(publisher("two", &["first", "second"])).id();
    store.drive(two, 0, batch(1), &stored(None, &blocks));
    assert_eq!(held(&store, "first", &[1, 2]), BTreeMap::from([(two, 2)]));
    assert_eq!(held(&store, "second", &[1, 2]), BTreeMap::new());
    // A rank's row takes its own rank's batches alone.
    let ranked = store
        .upsert(WorkerFacts {
            dp_rank: 1,
            dp_size: 2,
            ..publisher("ranked", &[MODEL])
        })
        .id();
    assert_eq!(
        store.drive(ranked, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Skipped,
        "another rank's batch"
    );
    assert_eq!(
        store.drive(ranked, 1, batch(1), &stored(None, &blocks)),
        BatchOutcome::Applied
    );
    assert_eq!(store.cursor(ranked, 1).expect("heard").applied, 1);
    // The same incarnation with the same first name keeps its blocks; under
    // another first name it starts over there.
    store.upsert(WorkerFacts {
        priority: 3,
        ..publisher("two", &["first", "second"])
    });
    assert_eq!(held(&store, "first", &[1, 2]), BTreeMap::from([(two, 2)]));
    store.upsert(publisher("two", &["second", "first"]));
    assert_eq!(held(&store, "first", &[1, 2]), BTreeMap::new());
    assert_eq!(store.indexed_blocks(two, 0), 0);
    store.drive(two, 0, batch(1), &stored(None, &blocks));
    assert_eq!(held(&store, "second", &[1, 2]), BTreeMap::from([(two, 2)]));
}

#[test]
fn a_row_past_the_ceiling_stands_counted_until_its_own_write_finds_a_place() {
    let store = Kept::new();
    let blocks = chain(&[1]);
    let ids: Vec<WorkerId> = (0..INDEX_WORKERS)
        .map(|n| admitted(&store, &format!("w{n}")))
        .collect();
    assert_eq!(store.unindexed_rows(), 0);
    let over = admitted(&store, "over");
    assert_eq!(store.unindexed_rows(), 1);
    assert_eq!(
        store.drive(over, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Skipped
    );
    // Written again while the index is full: one row stands out, however
    // often it is written.
    let rewritten = |priority| {
        store
            .upsert(WorkerFacts {
                priority,
                ..publisher("over", &[MODEL])
            })
            .id()
    };
    for priority in [1, 2] {
        assert_eq!(rewritten(priority), over);
        assert_eq!(store.unindexed_rows(), 1);
    }
    // A row leaves, and no write names the row past the ceiling: it is
    // still out, and the place is the next written row's.
    let leave = |id| {
        let revision = store.row(id).expect("the row").revision;
        store.remove(id, revision).expect("removed");
    };
    leave(ids[3]);
    assert_eq!(store.unindexed_rows(), 1);
    assert_eq!(
        store.drive(over, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Skipped
    );
    let next = admitted(&store, "next");
    assert_eq!(
        store.drive(next, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Applied
    );
    assert_eq!(rewritten(3), over);
    assert_eq!(store.unindexed_rows(), 1);
    // Another leaves: the row's own next write finds the place.
    leave(ids[4]);
    assert_eq!(rewritten(4), over);
    assert_eq!(store.unindexed_rows(), 0);
    assert_eq!(
        store.drive(over, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Applied
    );
    assert_eq!(
        held(&store, MODEL, &[1]),
        BTreeMap::from([(next, 1), (over, 1)])
    );
}

/// A lent body's write of `blocks` as a chain from the root: the lane's map
/// is taken for the write and put back.
fn write_lent(lane: &mut LaneWriter<'_>, blocks: &[StoredBlock]) {
    let mut map = std::mem::take(lane.map());
    let placed = lane.stored(blocks, None, &mut map);
    *lane.map() = map;
    placed.expect("stored");
}

/// A lent batch runs through the row's cursor. An admitted batch runs its
/// body once, inside the lane's turn, and what the body writes is the
/// row's. A batch the cursor skips or answers with a gap runs no body, and
/// the next batch goes on from the same cursor and map.
#[test]
fn a_lent_batch_runs_its_body_where_the_cursor_admits_it() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let blocks = chain(&[1, 2, 3]);
    let mut ran = 0;
    let mut body = |lane: &mut LaneWriter<'_>| {
        ran += 1;
        write_lent(lane, &blocks);
    };
    assert_eq!(
        store.admit_through(a, 0, batch(1), &mut body),
        BatchOutcome::Applied
    );
    // A duplicate at the cursor, a gap past it, another rank and a row the
    // store does not hold.
    assert_eq!(
        store.admit_through(a, 0, batch(1), &mut body),
        BatchOutcome::Skipped
    );
    assert_eq!(
        store.admit_through(a, 0, batch(5), &mut body),
        BatchOutcome::Gap {
            expected: 2,
            received: 5
        }
    );
    assert_eq!(
        store.admit_through(a, 1, batch(2), &mut body),
        BatchOutcome::Skipped
    );
    assert_eq!(
        store.admit_through(WorkerId(u64::MAX), 0, batch(1), &mut body),
        BatchOutcome::Skipped
    );
    assert_eq!(ran, 1);
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(a, 3)]));
    assert_eq!(store.indexed_blocks(a, 0), 3);

    let evicted = [Event::Removed(vec![blocks[2].seq_hash])];
    assert_eq!(store.drive(a, 0, batch(2), &evicted), BatchOutcome::Applied);
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(a, 2)]));
}

/// A lent body reads a value that moves each time the store empties the
/// rank: a resync, a restart its cursor reads, the worker reported gone.
/// It stands still between them, and the body reads it over a map that is
/// empty by then.
#[test]
fn a_lent_body_reads_each_emptying_of_its_rank() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let blocks = chain(&[1, 2, 3]);
    let lent = |sequence, clears| {
        let facts = BatchFacts {
            sequence,
            clears,
            ..BatchFacts::default()
        };
        let mut read = None;
        let outcome = store.admit_through(a, 0, facts, &mut |lane| {
            read = Some((lane.emptied(), lane.map().len()));
            write_lent(lane, &blocks);
        });
        assert_eq!(outcome, BatchOutcome::Applied);
        read.expect("the body ran")
    };
    let (first, held) = lent(10, false);
    assert_eq!(held, 0);
    assert_eq!(lent(11, false), (first, 3), "no emptying between the two");

    store.resync(a, Some(0), ResyncReason::DataLoss);
    let (resynced, held) = lent(20, false);
    assert_eq!(held, 0);
    assert_ne!(resynced, first);
    // A clear under the cursor is a restarted publisher: the cursor empties
    // the rank ahead of the body.
    let (restarted, held) = lent(5, true);
    assert_eq!(held, 0);
    assert_ne!(restarted, resynced);
    store.removed(a);
    let (gone, held) = lent(1, false);
    assert_eq!(held, 0);
    assert_ne!(gone, restarted);
}

/// The holder makes a row's lane again under the row's id: here the row
/// stops asking for events and asks again. A lane usually sees one resync,
/// its first snapshot, so two lanes that each counted from nothing would
/// read alike. The new lane reads another value than the old one did, and
/// a body that outlives the lane resets its state at the next batch.
#[test]
fn a_lane_made_again_under_one_row_id_reads_another_value() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let read = || {
        store.resync(a, Some(0), ResyncReason::Snapshot);
        let mut read = None;
        let outcome = store.admit_through(a, 0, batch(1), &mut |lane| {
            read = Some(lane.emptied());
        });
        assert_eq!(outcome, BatchOutcome::Applied);
        read.expect("the body ran")
    };
    let old = read();

    let quiet = WorkerFacts {
        signals: Signals::default(),
        ..publisher("a", &[MODEL])
    };
    assert_eq!(store.upsert(quiet).id(), a, "the row keeps its id");
    assert_eq!(
        store.admit_through(a, 0, batch(2), &mut |_| {}),
        BatchOutcome::Skipped,
        "a row that asks for no events holds no lane"
    );
    assert_eq!(store.upsert(publisher("a", &[MODEL])).id(), a);
    store.publish_now();
    assert_ne!(read(), old);
}

/// A lent body writes the row's view in the model's group views. The view
/// empties with the rank, and its groups stay. It leaves with the row: the
/// row that comes next finds a view of its own.
#[test]
fn a_rows_group_view_empties_with_its_rank_and_leaves_with_the_row() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let view_of = |id, sequence| {
        let mut view = None;
        let outcome = store.admit_through(id, 0, batch(sequence), &mut |lane| {
            view = Some(lane.groups());
        });
        assert_eq!(outcome, BatchOutcome::Applied);
        view.expect("the body ran")
    };
    let view = view_of(a, 1);
    view.learn(1, Some(GroupKind::State), 16);
    view.group_stored(1, &[SequenceHash(7)]);
    let blocks = |view: &kv_index::WorkerGroups| view.pending_blocks() + view.retained_blocks();
    assert_eq!(blocks(&view), 1);
    assert!(Arc::ptr_eq(&view, &view_of(a, 2)));

    store.resync(a, Some(0), ResyncReason::DataLoss);
    assert_eq!(blocks(&view), 0, "the view empties with the rank");
    assert!(view.knows(1), "its groups stay");

    let successor = store
        .upsert(WorkerFacts {
            incarnation: 2,
            ..publisher("a", &[MODEL])
        })
        .id();
    assert_ne!(successor, a);
    let next = view_of(successor, 1);
    assert!(!Arc::ptr_eq(&view, &next));
    assert!(!next.knows(1), "the successor's view is its own");
}

/// A lent body that unwinds leaves its rank half written. The store has
/// the lane start over before the unwind goes on, as where the worker was
/// reported gone: the rank is empty, the cursor reads nothing, and the next
/// body reads another value over an empty map.
#[test]
fn a_lent_body_that_unwinds_starts_its_lane_over() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let blocks = chain(&[1, 2, 3]);
    let mut first = None;
    let outcome = store.admit_through(a, 0, batch(1), &mut |lane| {
        first = Some(lane.emptied());
        write_lent(lane, &blocks);
    });
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(store.indexed_blocks(a, 0), 3);
    assert!(store.cursor(a, 0).is_some());

    let more = chain(&[4, 5]);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        store.admit_through(a, 0, batch(2), &mut |lane| {
            write_lent(lane, &more);
            panic!("the body's rules failed behind a write");
        })
    }));
    assert!(unwound.is_err());
    assert_eq!(store.indexed_blocks(a, 0), 0, "the rank is empty");
    assert!(store.cursor(a, 0).is_none(), "the cursor starts over");

    let mut next = None;
    let outcome = store.admit_through(a, 0, batch(1), &mut |lane| {
        next = Some((lane.emptied(), lane.map().len()));
    });
    assert_eq!(outcome, BatchOutcome::Applied);
    let (next, held) = next.expect("the body ran");
    assert_eq!(held, 0);
    assert_ne!(Some(next), first);
}

#[test]
fn a_snapshots_start_a_long_gap_and_a_clear_among_the_events_each_empty_the_rank() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let old = chain(&[1, 2, 3]);
    let new = chain(&[7, 8]);
    store.drive(a, 0, batch(1), &stored(None, &old));
    // A snapshot's start empties the rank, and each of its chunks adds.
    let chunk = BatchFacts {
        sequence: 40,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
    };
    store.resync(a, None, ResyncReason::Snapshot);
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::new());
    assert_eq!(
        store.drive(a, 0, chunk, &stored(None, &new[..1])),
        BatchOutcome::Applied
    );
    let rest = stored(Some(new[0].seq_hash), &new[1..]);
    assert_eq!(store.drive(a, 0, chunk, &rest), BatchOutcome::Applied);
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::from([(a, 2)]));
    assert_eq!(store.resyncs(ResyncReason::Snapshot), 1);
    // A gap no replay fills, longer than the state is kept across.
    assert_eq!(
        store.drive(a, 0, batch(50), &stored(None, &old)),
        BatchOutcome::Gap {
            expected: 41,
            received: 50
        }
    );
    let far = 42 + GAP_CLEAR_THRESHOLD;
    assert_eq!(
        store.drive(a, 0, batch(far), &stored(None, &old[..1])),
        BatchOutcome::Applied
    );
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::new());
    assert_eq!(held(&store, MODEL, &[1]), BTreeMap::from([(a, 1)]));
    assert_eq!(store.resyncs(ResyncReason::GapCleared), 1);
    // A clear among the events of a batch below the cursor is a restarted
    // publisher, said in the header: the blocks stored after it stay.
    let restarted = vec![
        Event::Cleared,
        Event::Stored {
            parent: None,
            blocks: new.clone(),
        },
    ];
    assert_eq!(
        store.drive(a, 0, batch(far - 5), &restarted),
        BatchOutcome::Applied
    );
    assert_eq!(held(&store, MODEL, &[1]), BTreeMap::new());
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::from([(a, 2)]));
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(store.cursor(a, 0).expect("heard").applied, far - 5);
}

/// One worker of the reference index, emptied by the lane's own admission
/// and written by the cases' events.
struct Reference<'a> {
    index: &'a mut ReferenceIndexer,
    worker: u32,
}

impl Blocks for Reference<'_> {
    fn cleared(&mut self) {
        self.index.apply_cleared(self.worker);
    }
}

impl Written for Reference<'_> {
    fn stored(
        &mut self,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
    ) -> Result<(), ApplyError> {
        self.index.apply_stored(self.worker, blocks, parent)
    }

    fn removed(&mut self, hashes: &[SequenceHash]) {
        self.index.apply_removed(self.worker, hashes);
    }

    fn cleared(&mut self) {
        Blocks::cleared(self);
    }
}

/// SplitMix64: a stream's only randomness, so a failing seed replays.
struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const WORKERS: usize = 5;
const PROMPTS: usize = 8;
const LENGTH: usize = 12;
const STEPS: usize = 1_500;

/// The prompts the engines serve: each starts from nothing or from the
/// head of an earlier one, so the workers' chains share prefixes and fork.
fn prompts(mix: &mut Mix) -> Vec<Vec<u64>> {
    let mut all: Vec<Vec<u64>> = Vec::with_capacity(PROMPTS);
    for _ in 0..PROMPTS {
        let mut prompt = if all.is_empty() || mix.below(3) == 0 {
            Vec::new()
        } else {
            let from = &all[mix.below(all.len())];
            from[..=mix.below(LENGTH - 1)].to_vec()
        };
        while prompt.len() < LENGTH {
            prompt.push(mix.next() | 1);
        }
        all.push(prompt);
    }
    all
}

/// One engine's cache: the blocks it holds by name, each with its parent's
/// name, and its publisher's counter.
#[derive(Default)]
struct Engine {
    held: BTreeMap<SequenceHash, (Option<SequenceHash>, ContentHash, usize)>,
    sequence: u64,
}

impl Engine {
    /// Serve the first `upto` blocks of `prompt`: every block not held is
    /// stored, each run of them under the block before it.
    fn serve(&mut self, prompt: &[u64], upto: usize) -> Vec<Event> {
        let blocks = chain(&prompt[..upto]);
        let mut events = Vec::new();
        let mut run: Vec<StoredBlock> = Vec::new();
        let mut run_parent = None;
        for (depth, block) in blocks.iter().enumerate() {
            let parent = depth.checked_sub(1).map(|at| blocks[at].seq_hash);
            if self.held.contains_key(&block.seq_hash) {
                if !run.is_empty() {
                    events.push(Event::Stored {
                        parent: run_parent,
                        blocks: std::mem::take(&mut run),
                    });
                }
                continue;
            }
            if run.is_empty() {
                run_parent = parent;
            }
            self.held
                .insert(block.seq_hash, (parent, block.content_hash, depth));
            run.push(*block);
        }
        if !run.is_empty() {
            events.push(Event::Stored {
                parent: run_parent,
                blocks: run,
            });
        }
        events
    }

    /// Evict up to `count` blocks, wherever they sit in their chains.
    fn evict(&mut self, mix: &mut Mix, count: usize) -> Vec<Event> {
        let mut names = Vec::new();
        for _ in 0..count.min(self.held.len()) {
            let at = mix.below(self.held.len());
            if let Some(&name) = self.held.keys().nth(at) {
                self.held.remove(&name);
                names.push(name);
            }
        }
        if names.is_empty() {
            Vec::new()
        } else {
            vec![Event::Removed(names)]
        }
    }

    /// The cache as a relay retells it: every block under its parent,
    /// parents first, in two chunks.
    fn snapshot(&self) -> [Vec<Event>; 2] {
        let mut blocks: Vec<_> = self.held.iter().collect();
        blocks.sort_by_key(|(name, (_, _, depth))| (*depth, **name));
        let half = blocks.len().div_ceil(2);
        let mut chunks = [Vec::new(), Vec::new()];
        for (n, (name, (parent, content, _))) in blocks.into_iter().enumerate() {
            chunks[usize::from(n >= half)].push(Event::Stored {
                parent: *parent,
                blocks: vec![StoredBlock {
                    seq_hash: *name,
                    content_hash: *content,
                }],
            });
        }
        chunks
    }
}

/// What the wire does with a worker's next batches.
enum Wire {
    Live,
    /// A batch held back: the next reveals the gap and the replay fills it.
    Held(BatchFacts, Vec<Event>),
    /// A batch lost for good: the next reveals the gap and is lost with it.
    Lost,
    /// The gap was revealed and no replay comes: the next is lost history.
    Revealed,
}

/// One batch on the reference index as a lane takes it: through the lane's
/// own admission, which reads the batch's [`header`], and the events
/// written where the cursor admits the batch. The stores that came under a
/// parent the worker does not hold are added to `parentless`.
fn refer(
    cursor: &mut RankCursor,
    blocks: &mut Reference<'_>,
    facts: BatchFacts,
    events: &[Event],
    parentless: &mut u64,
) -> BatchOutcome {
    match by_cursor(cursor, blocks, header(facts, events)) {
        Ok(_) => {
            *parentless += write(blocks, events);
            BatchOutcome::Applied
        }
        Err(outcome) => outcome,
    }
}

/// The tables' index answers every lookup as the reference index does when
/// both are written by the lane's admission, batch for batch: the stream
/// evicts in the middle of chains, clears, restarts its publisher, repeats,
/// holds back and loses batches, and is retold by snapshots.
#[test]
fn the_sinks_apply_path_holds_the_index_to_the_reference_over_lossy_streams() {
    for seed in 1..=8u64 {
        let mut mix = Mix(seed);
        let prompts = prompts(&mut mix);
        let store = Kept::new();
        let ids: Vec<WorkerId> = (0..WORKERS)
            .map(|n| admitted(&store, &format!("w{n}")))
            .collect();
        let mut reference = ReferenceIndexer::new();
        let mut cursors = [RankCursor::default(); WORKERS];
        let mut parentless = 0u64;
        let mut engines: Vec<Engine> = (0..WORKERS).map(|_| Engine::default()).collect();
        let mut wires: Vec<Wire> = (0..WORKERS).map(|_| Wire::Live).collect();
        let mut compared = 0u64;
        for step in 0..STEPS {
            let w = mix.below(WORKERS);
            let mut deliver = |facts: BatchFacts, events: &[Event]| {
                let outcome = store.drive(ids[w], 0, facts, events);
                let mut blocks = Reference {
                    index: &mut reference,
                    worker: w as u32,
                };
                let expected = refer(&mut cursors[w], &mut blocks, facts, events, &mut parentless);
                assert_eq!(outcome, expected, "seed {seed} step {step}");
            };
            let engine = &mut engines[w];
            let events = match mix.below(12) {
                0 | 1 => engine.evict(&mut mix, 1 + step % 4),
                2 if mix.below(6) == 0 => {
                    engine.held.clear();
                    vec![Event::Cleared]
                }
                _ => {
                    let prompt = &prompts[mix.below(PROMPTS)];
                    engine.serve(prompt, 1 + mix.below(LENGTH))
                }
            };
            if events.is_empty() {
                continue;
            }
            engine.sequence += 1;
            let facts = batch(engine.sequence);
            match std::mem::replace(&mut wires[w], Wire::Live) {
                Wire::Held(held_facts, held_events) => {
                    deliver(facts, &events);
                    deliver(held_facts, &held_events);
                    deliver(facts, &events);
                }
                Wire::Lost => {
                    deliver(facts, &events);
                    wires[w] = Wire::Revealed;
                }
                Wire::Revealed => deliver(facts, &events),
                Wire::Live => match mix.below(40) {
                    0 => {
                        deliver(facts, &events);
                        deliver(facts, &events);
                    }
                    1 => wires[w] = Wire::Held(facts, events),
                    2 => wires[w] = Wire::Lost,
                    3 => {
                        // A missed stretch too long to keep the state.
                        engine.sequence += 2_000;
                        wires[w] = Wire::Lost;
                    }
                    4 => {
                        // The publisher starts over on a new connection,
                        // its cache empty.
                        deliver(facts, &events);
                        engine.held.clear();
                        engine.sequence = 0;
                        store.reconnected(ids[w]);
                        cursors[w].reconnected();
                    }
                    5 => {
                        // A relay retells the cache: the start is said to
                        // the row, then each chunk adds.
                        store.resync(ids[w], None, ResyncReason::Snapshot);
                        cursors[w].reset();
                        let mut blocks = Reference {
                            index: &mut reference,
                            worker: w as u32,
                        };
                        Blocks::cleared(&mut blocks);
                        let facts = BatchFacts {
                            snapshot: Some(SnapshotChunk {
                                unknown_before: false,
                            }),
                            ..facts
                        };
                        for chunk in &engine.snapshot() {
                            let outcome = store.drive(ids[w], 0, facts, chunk);
                            let expected =
                                refer(&mut cursors[w], &mut blocks, facts, chunk, &mut parentless);
                            assert_eq!(outcome, expected, "seed {seed} step {step}");
                        }
                        // The engine's own cache is the answer the reference
                        // cannot give: a retelling leaves all of it, alone.
                        assert_eq!(
                            store.indexed_blocks(ids[w], 0),
                            engine.held.len(),
                            "seed {seed} step {step}: the retold cache"
                        );
                    }
                    _ => deliver(facts, &events),
                },
            }
            for _ in 0..3 {
                let prompt = &prompts[mix.below(PROMPTS)];
                let mut request = prompt[..=mix.below(LENGTH)].to_vec();
                if mix.below(5) == 0 {
                    // A request that leaves the prompt at its last block.
                    if let Some(last) = request.last_mut() {
                        *last ^= 2;
                    }
                }
                let hashes: Vec<ContentHash> = request.iter().map(|&c| ContentHash(c)).collect();
                let expected: BTreeMap<WorkerId, u32> = reference
                    .find_matches(&hashes)
                    .into_iter()
                    .map(|(worker, blocks)| (ids[worker as usize], blocks))
                    .collect();
                assert_eq!(
                    held(&store, MODEL, &request),
                    expected,
                    "seed {seed} step {step}: the request {request:?}"
                );
                compared += u64::from(!expected.is_empty());
            }
            for (worker, id) in ids.iter().enumerate() {
                assert_eq!(
                    store.indexed_blocks(*id, 0),
                    reference.worker_block_count(worker as u32),
                    "seed {seed} step {step}: the blocks of worker {worker}"
                );
            }
        }
        assert!(
            compared > 500,
            "seed {seed}: {compared} lookups found a holder"
        );
        assert!(
            parentless > 0,
            "seed {seed}: no store met a parent the index had lost"
        );
    }
}

/// Rows apply at once, each through its own lane, while a reader looks the
/// index up: what each holds at the end is what it stored.
#[test]
fn rows_apply_at_once_beside_a_reader() {
    const ROWS: usize = 4;
    const BATCHES: u64 = 400;
    let store = Kept::new();
    let ids: Vec<WorkerId> = (0..ROWS)
        .map(|n| admitted(&store, &format!("w{n}")))
        .collect();
    // One shared head of four blocks, then each row's own tail.
    let head = [11, 12, 13, 14];
    std::thread::scope(|scope| {
        for (row, &id) in ids.iter().enumerate() {
            let store = &store;
            scope.spawn(move || {
                let mut contents = head.to_vec();
                let mut blocks = chain(&contents);
                store.drive(id, 0, batch(1), &stored(None, &blocks));
                for sequence in 2..=BATCHES {
                    contents.push(1_000 * (row as u64 + 1) + sequence);
                    let next = chain(&contents);
                    let parent = blocks.last().map(|block| block.seq_hash);
                    let outcome = store.drive(
                        id,
                        0,
                        batch(sequence),
                        &stored(parent, &next[blocks.len()..]),
                    );
                    assert_eq!(outcome, BatchOutcome::Applied);
                    blocks = next;
                }
            });
        }
        let store = &store;
        scope.spawn(move || {
            for _ in 0..2_000 {
                for (_, blocks) in store.kv().overlaps(MODEL, &head) {
                    assert!(blocks <= 4);
                }
            }
        });
    });
    assert_eq!(
        held(&store, MODEL, &head),
        ids.iter().map(|&id| (id, 4)).collect()
    );
    for (row, &id) in ids.iter().enumerate() {
        assert_eq!(store.indexed_blocks(id, 0), 3 + BATCHES as usize);
        let mut own = head.to_vec();
        own.extend((2..=BATCHES).map(|sequence| 1_000 * (row as u64 + 1) + sequence));
        let all = held(&store, MODEL, &own);
        assert_eq!(all[&id], own.len() as u32);
        assert!(all
            .iter()
            .all(|(other, blocks)| *other == id || *blocks == 4));
    }
}

#[test]
fn a_row_that_stops_asking_for_events_leaves_its_lane_and_its_blocks() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let blocks = chain(&[1, 2, 3]);
    assert_eq!(
        store.drive(a, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Applied
    );
    assert_eq!(
        (store.kv().indexes(), store.kv().held_blocks(MODEL)),
        (1, 3)
    );
    let again = store
        .upsert(WorkerFacts {
            signals: Signals::default(),
            ..publisher("a", &[MODEL])
        })
        .id();
    assert_eq!(again, a, "the same row");
    assert_eq!(store.indexed_blocks(a, 0), 0);
    assert_eq!(
        (store.kv().indexes(), store.kv().held_blocks(MODEL)),
        (0, 0)
    );
    assert_eq!(
        store.drive(a, 0, batch(2), &stored(None, &blocks)),
        BatchOutcome::Skipped
    );
}

#[test]
fn a_row_moved_to_another_first_model_leaves_nothing_in_the_old_index() {
    let store = Kept::new();
    let two = store.upsert(publisher("two", &["first", "second"])).id();
    let blocks = chain(&[1, 2]);
    store.drive(two, 0, batch(1), &stored(None, &blocks));
    assert_eq!(
        (store.kv().indexes(), store.kv().held_blocks("first")),
        (1, 2)
    );
    assert_eq!(
        store.upsert(publisher("two", &["second", "first"])).id(),
        two
    );
    // The old index went with its last lane; the new one starts empty.
    assert_eq!(
        (store.kv().indexes(), store.kv().held_blocks("first")),
        (1, 0)
    );
    assert_eq!(store.kv().held_blocks("second"), 0);
}

/// A snapshot is an engine's and a lane is a rank's. The collector says the
/// start to every row of the engine, and the relay's chunks, numbered over
/// the ranks with the clear in the first alone, only add. Each rank holds
/// what the snapshot holds for it, and a rank it holds nothing for is empty
/// with its cursor started over.
#[test]
fn a_snapshot_said_to_every_rank_of_its_engine_leaves_each_what_the_snapshot_holds() {
    let store = Kept::new();
    let ranks: Vec<WorkerId> = (0..3)
        .map(|rank| store.upsert(ranked("e", rank, 3)).id())
        .collect();
    let old = chain(&[1, 2, 3]);
    for (rank, &row) in (0u16..).zip(&ranks) {
        assert_eq!(
            store.drive(row, rank, batch(5), &stored(None, &old)),
            BatchOutcome::Applied
        );
    }
    for &row in &ranks {
        store.resync(row, None, ResyncReason::Snapshot);
    }
    // The relay's first chunk is rank 0's and carries the clear; its second
    // is rank 1's; rank 2 holds nothing now, so no chunk is its own.
    let chunk = BatchFacts {
        sequence: 40,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
    };
    let new = chain(&[7, 8]);
    let first = vec![
        Event::Cleared,
        Event::Stored {
            parent: None,
            blocks: new.clone(),
        },
    ];
    assert_eq!(
        store.drive(ranks[0], 0, chunk, &first),
        BatchOutcome::Applied
    );
    assert_eq!(
        store.drive(ranks[1], 1, chunk, &stored(None, &new)),
        BatchOutcome::Applied
    );
    let blocks: Vec<usize> = (0u16..)
        .zip(&ranks)
        .map(|(rank, &row)| store.indexed_blocks(row, rank))
        .collect();
    assert_eq!(blocks, vec![2, 2, 0]);
    assert_eq!(store.resyncs(ResyncReason::Snapshot), 3, "one a row");
    // The rank the snapshot left out starts over: a batch below where it
    // stood is its first, not a late one.
    assert_eq!(
        store.drive(ranks[2], 2, batch(3), &stored(None, &old[..1])),
        BatchOutcome::Applied
    );
    assert_eq!(store.indexed_blocks(ranks[2], 2), 1);
}

/// A second snapshot with no live batch between: its start is said again,
/// and nothing of the first is left. A chunk with no start said empties
/// nothing: it adds to what its rank holds.
#[test]
fn a_second_snapshot_leaves_nothing_of_the_first_and_a_chunk_alone_only_adds() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let chunk = |sequence| BatchFacts {
        sequence,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
    };
    let (first, second) = (chain(&[1, 2, 3]), chain(&[7, 8]));
    store.resync(a, None, ResyncReason::Snapshot);
    assert_eq!(
        store.drive(a, 0, chunk(40), &stored(None, &first)),
        BatchOutcome::Applied
    );
    store.resync(a, None, ResyncReason::Snapshot);
    assert_eq!(
        store.drive(a, 0, chunk(40), &stored(None, &second)),
        BatchOutcome::Applied
    );
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::new());
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::from([(a, 2)]));
    assert_eq!(
        store.drive(a, 0, chunk(41), &stored(None, &first)),
        BatchOutcome::Applied
    );
    assert_eq!(store.indexed_blocks(a, 0), 5);
    assert_eq!(store.resyncs(ResyncReason::Snapshot), 2);
    assert_eq!(store.cursor(a, 0).expect("heard").applied, 41);
}

/// A snapshot its stream did not finish cannot be trusted past what it
/// showed. The cursor starts over, so the next subscription asks from zero,
/// and the blocks of its chunks stay until the next snapshot's start. Every
/// other reason empties the rank, and a rank that is not the row's resets
/// nothing.
#[test]
fn an_abandoned_snapshot_keeps_its_blocks_and_starts_its_cursor_over() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let chunk = |sequence| BatchFacts {
        sequence,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
    };
    let (first, second) = (chain(&[1, 2, 3]), chain(&[7, 8]));
    store.resync(a, None, ResyncReason::Snapshot);
    assert_eq!(
        store.drive(a, 0, chunk(9), &stored(None, &first)),
        BatchOutcome::Applied
    );
    store.resync(a, Some(1), ResyncReason::DataLoss);
    assert_eq!(store.cursor(a, 0).expect("heard").applied, 9, "rank 1");
    assert_eq!(store.indexed_blocks(a, 0), 3);

    store.resync(a, Some(0), ResyncReason::SnapshotAbandoned);
    assert_eq!(store.cursor(a, 0), Some(Default::default()), "from zero");
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(a, 3)]));
    assert_eq!(store.resyncs(ResyncReason::SnapshotAbandoned), 1);
    // The stream that follows is taken from wherever it starts, and its
    // snapshot's start replaces what the abandoned one showed.
    store.resync(a, None, ResyncReason::Snapshot);
    assert_eq!(store.indexed_blocks(a, 0), 0);
    assert_eq!(
        store.drive(a, 0, chunk(4), &stored(None, &second)),
        BatchOutcome::Applied
    );
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::from([(a, 2)]));

    store.resync(a, Some(0), ResyncReason::DataLoss);
    assert_eq!(store.cursor(a, 0), Some(Default::default()), "from zero");
    assert_eq!(store.indexed_blocks(a, 0), 0);
}

/// What a batch that clears leaves owes nothing to what came before it,
/// wherever the clear stands among its events: below the cursor such a batch
/// is a restarted publisher's, applied whole, and the stream goes on from
/// it.
#[test]
fn a_clear_in_the_middle_of_a_batch_below_the_cursor_is_a_restart() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let (old, new) = (chain(&[1, 2, 3]), chain(&[7, 8]));
    store.drive(a, 0, batch(9), &stored(None, &old));
    let middle = vec![
        Event::Stored {
            parent: None,
            blocks: chain(&[5]),
        },
        Event::Cleared,
        Event::Stored {
            parent: None,
            blocks: new,
        },
    ];
    assert_eq!(store.drive(a, 0, batch(4), &middle), BatchOutcome::Applied);
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::new());
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::from([(a, 2)]));
    assert_eq!(store.indexed_blocks(a, 0), 2);
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(store.cursor(a, 0).expect("heard").applied, 4);
    assert_eq!(
        store.drive(a, 0, batch(5), &stored(None, &old[..1])),
        BatchOutcome::Applied
    );
}

/// A row written at another rank starts over there: its lane is made anew
/// and empty, and a batch of its old rank is skipped.
#[test]
fn a_row_written_at_another_rank_starts_over_there() {
    let store = Kept::new();
    let row = store.upsert(ranked("e", 0, 2)).id();
    let blocks = chain(&[1, 2, 3]);
    assert_eq!(
        store.drive(row, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Applied
    );
    let moved = WorkerFacts {
        dp_rank: 1,
        ..ranked("e", 0, 2)
    };
    assert_eq!(store.upsert(moved).id(), row, "the same row");
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::new());
    assert_eq!(
        store.drive(row, 0, batch(2), &stored(None, &blocks)),
        BatchOutcome::Skipped,
        "its old rank"
    );
    assert_eq!(store.cursor(row, 1), None, "unheard at its new rank");
    assert_eq!(
        store.drive(row, 1, batch(1), &stored(None, &blocks[..1])),
        BatchOutcome::Applied
    );
    assert_eq!(store.indexed_blocks(row, 1), 1);
}

#[test]
fn a_forgotten_block_size_is_gone_and_a_new_one_stands() {
    let tables = KvTables::default();
    let model = "m";
    tables.set_block_size(model, 32);
    tables.set_block_size("other", 64);
    tables.forget_block_size(model);
    assert_eq!(tables.block_size(model), None);
    assert_eq!(tables.block_size("other"), Some(64));
    tables.set_block_size(model, 16);
    assert_eq!(tables.block_size(model), Some(16));
}

/// A row whose signals ask for events, at `rank`: the tables index its
/// blocks.
fn publishing(store: &Kept, key: &str, rank: u16) -> WorkerId {
    let facts = WorkerFacts {
        dp_rank: rank,
        ..publisher(key, &[MODEL])
    };
    store.upsert(facts).id()
}

/// What the batch of `sequence` writes in these cases, as the body its
/// row's lane is lent to: one block of its own at a chain's start, so the
/// blocks a rank holds count the batches applied since its last clear.
fn one_block(sequence: u64) -> impl FnMut(&mut LaneWriter<'_>) {
    move |lane| {
        let block = StoredBlock {
            seq_hash: SequenceHash(1_000 + sequence),
            content_hash: ContentHash(2_000 + sequence),
        };
        let mut map = std::mem::take(lane.map());
        let placed = lane.stored(&[block], None, &mut map);
        *lane.map() = map;
        placed.expect("stored");
    }
}

#[test]
fn a_reorder_that_moves_the_first_model_moves_the_rows_lane_with_it() {
    let store = Kept::new();
    let sink = &store;
    let mut stated = WorkerFacts {
        models: vec!["m".to_owned(), "n".to_owned()],
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..publisher("w", &[MODEL])
    };
    let id = store.upsert(stated.clone()).id();
    for seq in 1..=3 {
        sink.admit_through(id, 0, batch(seq), &mut one_block(seq));
    }
    let held = || (store.kv().held_blocks("m"), store.kv().held_blocks("n"));
    assert_eq!(held(), (3, 0));
    // The same two the other way round, written in place. A row's events
    // are keyed by its first model, and the lane moves with it in the same
    // write: no block stays under the old key, and the lane made anew is
    // unheard, which tells a collector to feed it from a snapshot.
    stated.models.reverse();
    assert_eq!(store.upsert(stated).id(), id);
    assert_eq!(held(), (0, 0));
    assert_eq!(sink.cursor(id, 0), None);
    assert_eq!(
        sink.admit_through(id, 0, batch(1), &mut one_block(1)),
        BatchOutcome::Applied
    );
    assert_eq!(held(), (0, 1));
}

#[test]
fn kv_batches_apply_in_sequence_skip_duplicates_and_ask_one_replay_per_gap() {
    let store = Kept::new();
    let sink = &store;
    let id = publishing(&store, "w", 0);
    assert_eq!(sink.cursor(id, 0), None, "a rank never heard from");
    assert_eq!(
        sink.admit_through(id, 0, batch(17), &mut one_block(17)),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink.admit_through(id, 0, batch(18), &mut one_block(18)),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink.admit_through(id, 0, batch(18), &mut one_block(18)),
        BatchOutcome::Skipped,
        "a duplicate"
    );
    assert_eq!(sink.cursor(id, 0).expect("heard").applied, 18);
    assert_eq!(
        sink.admit_through(id, 0, batch(25), &mut one_block(25)),
        BatchOutcome::Gap {
            expected: 19,
            received: 25
        }
    );
    assert!(sink.cursor(id, 0).expect("heard").replay_pending);
    for seq in 19..=25 {
        assert_eq!(
            sink.admit_through(id, 0, batch(seq), &mut one_block(seq)),
            BatchOutcome::Applied,
            "the replay fills the gap"
        );
    }
    assert_eq!(store.indexed_blocks(id, 0), 9);
    assert_eq!(
        sink.admit_through(id, 0, batch(40), &mut one_block(40)),
        BatchOutcome::Gap {
            expected: 26,
            received: 40
        }
    );
    assert_eq!(
        sink.admit_through(id, 0, batch(50), &mut one_block(50)),
        BatchOutcome::Applied,
        "a second gap is lost history, applied"
    );
    let cursor = sink.cursor(id, 0).expect("heard");
    assert!(cursor.degraded && !cursor.replay_pending);
    assert_eq!(
        store.indexed_blocks(id, 0),
        10,
        "a small gap keeps the state"
    );
    let second = publishing(&store, "w/1", 1);
    assert_eq!(
        sink.admit_through(second, 1, batch(3), &mut one_block(3)),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink.cursor(second, 1).expect("heard").applied,
        3,
        "each rank its own counter"
    );
    assert_eq!(
        sink.admit_through(id, 1, batch(3), &mut one_block(3)),
        BatchOutcome::Skipped,
        "a batch of a rank the row is not"
    );
    assert_eq!(
        sink.admit_through(WorkerId(9), 0, batch(1), &mut one_block(1)),
        BatchOutcome::Skipped,
        "a batch of a worker the store holds no row for"
    );
}

/// The same sequence below the cursor is a late duplicate on the connection
/// that produced it and a restarted publisher on a fresh one; neither a
/// clear nor the restart window is needed to tell them apart.
#[test]
fn a_fresh_connection_below_the_cursor_is_a_restart_where_a_late_duplicate_is_not() {
    let store = Kept::new();
    let sink = &store;
    let id = publishing(&store, "w", 0);
    for seq in 1..=5 {
        assert_eq!(
            sink.admit_through(id, 0, batch(seq), &mut one_block(seq)),
            BatchOutcome::Applied
        );
    }
    assert_eq!(
        sink.admit_through(id, 0, batch(3), &mut one_block(3)),
        BatchOutcome::Skipped,
        "a late duplicate on the same connection"
    );
    assert_eq!(sink.cursor(id, 0).expect("heard").applied, 5);
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 0);
    sink.reconnected(id);
    assert_eq!(
        sink.admit_through(id, 0, batch(3), &mut one_block(3)),
        BatchOutcome::Applied,
        "the same sequence on a fresh connection is a restarted publisher"
    );
    let cursor = sink.cursor(id, 0).expect("heard");
    assert_eq!((cursor.applied, cursor.degraded), (3, false));
    assert_eq!(store.indexed_blocks(id, 0), 1, "the rank was cleared first");
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        sink.admit_through(id, 0, batch(4), &mut one_block(4)),
        BatchOutcome::Applied,
        "the new life continues from there"
    );
    assert_eq!(sink.cursor(id, 0).expect("heard").applied, 4);
}

#[test]
fn a_publisher_restart_and_a_resync_clear_the_rank_and_a_removal_forgets_it() {
    let store = Kept::new();
    let sink = &store;
    let id = publishing(&store, "w", 0);
    for seq in 1..=5 {
        assert_eq!(
            sink.admit_through(id, 0, batch(seq), &mut one_block(seq)),
            BatchOutcome::Applied
        );
    }
    let clearing = BatchFacts {
        sequence: 2,
        clears: true,
        snapshot: None,
    };
    assert_eq!(
        sink.admit_through(id, 0, clearing, &mut one_block(2)),
        BatchOutcome::Applied,
        "a clear below the cursor is a restarted publisher"
    );
    assert_eq!(store.indexed_blocks(id, 0), 1, "the rank was cleared first");
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    sink.reconnected(id);
    assert_eq!(
        sink.admit_through(id, 0, batch(1), &mut one_block(1)),
        BatchOutcome::Applied,
        "below the cursor on a fresh connection: a restart too"
    );
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 2);
    for seq in 2..=4 {
        sink.admit_through(id, 0, batch(seq), &mut one_block(seq));
    }
    assert_eq!(store.indexed_blocks(id, 0), 4);
    sink.resync(id, Some(0), ResyncReason::OutOfRange);
    assert_eq!(store.indexed_blocks(id, 0), 0);
    assert_eq!(sink.cursor(id, 0).expect("heard").applied, 0);
    assert_eq!(store.resyncs(ResyncReason::OutOfRange), 1);
    let chunk = BatchFacts {
        sequence: 90,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: true,
        }),
    };
    sink.resync(id, Some(0), ResyncReason::Snapshot);
    assert_eq!(
        sink.admit_through(id, 0, chunk, &mut one_block(90)),
        BatchOutcome::Applied
    );
    let cursor = sink.cursor(id, 0).expect("heard");
    assert_eq!((cursor.applied, cursor.degraded), (90, true));
    assert_eq!(store.resyncs(ResyncReason::Snapshot), 1);
    assert_eq!(
        sink.admit_through(id, 0, batch(91), &mut one_block(91)),
        BatchOutcome::Applied,
        "live batches continue after the snapshot's stamp"
    );
    assert_eq!(store.indexed_blocks(id, 0), 2);
    sink.removed(id);
    assert_eq!(sink.cursor(id, 0), None);
    assert_eq!(store.indexed_blocks(id, 0), 0);
    sink.set_block_size("m", 16);
    sink.set_block_size("m", 8);
    assert_eq!(sink.block_size("m"), Some(16), "only ever raised");
    sink.set_block_size("m", 32);
    assert_eq!(sink.block_size("m"), Some(32));
}

/// The cases of a controller's summary of the indexes ([`KvTables::summary`]).
#[cfg(feature = "controller")]
mod summary {
    use std::{sync::mpsc, time::Duration};

    use super::{super::KvSummary, *};

    /// How long a case waits for a thread that must answer.
    const PATIENCE: Duration = Duration::from_secs(10);

    fn named(models: &[&str]) -> Vec<String> {
        models.iter().map(ToString::to_string).collect()
    }

    /// A lane is counted by what its cursor reads. One not heard from is a
    /// lane and in neither rank count. A heard one is live, or it is
    /// resyncing: a replay asked, a set a gap left partial, or both. A
    /// block two rows hold counts twice.
    #[test]
    fn the_summary_counts_each_lane_by_its_cursor() {
        let store = Kept::new();
        let quiet = admitted(&store, "quiet");
        let live = admitted(&store, "live");
        let asks = admitted(&store, "asks");
        let partial = admitted(&store, "partial");
        let both = admitted(&store, "both");
        let blocks = stored(None, &chain(&[1, 2, 3]));
        let gap = |expected: u64, received: u64| BatchOutcome::Gap { expected, received };

        assert_eq!(
            store.drive(live, 0, batch(1), &blocks),
            BatchOutcome::Applied
        );
        assert_eq!(store.drive(live, 0, batch(2), &[]), BatchOutcome::Applied);
        // A gap asks a replay, and the batch that showed it is not applied.
        assert_eq!(
            store.drive(asks, 0, batch(1), &blocks),
            BatchOutcome::Applied
        );
        assert_eq!(store.drive(asks, 0, batch(3), &[]), gap(2, 3));
        // A second gap is lost history: the set is partial until a resync.
        for row in [partial, both] {
            assert_eq!(store.drive(row, 0, batch(1), &[]), BatchOutcome::Applied);
            assert_eq!(store.drive(row, 0, batch(3), &[]), gap(2, 3));
            assert_eq!(store.drive(row, 0, batch(5), &[]), BatchOutcome::Applied);
        }
        assert_eq!(store.drive(both, 0, batch(8), &[]), gap(6, 8));
        let read = |row: WorkerId| {
            let cursor = store.cursor(row, 0)?;
            Some((cursor.replay_pending, cursor.degraded))
        };
        assert_eq!(
            [quiet, live, asks, partial, both].map(read),
            [
                None,
                Some((false, false)),
                Some((true, false)),
                Some((false, true)),
                Some((true, true))
            ]
        );
        assert_eq!(
            store.kv().summary(&[]),
            KvSummary {
                blocks: 6,
                lanes: 5,
                live: 1,
                resyncing: 3,
                indexes: 1,
            }
        );
    }

    /// The summary tells the indexes of the models named, and every index
    /// where none is named. A row of two models writes its first model's
    /// index alone, a name said twice is one index, and a model no lane
    /// writes has none.
    #[test]
    fn the_summary_tells_the_indexes_of_the_models_named() {
        let store = Kept::new();
        let first = store.upsert(publisher("a", &["model-a"])).id();
        store.upsert(publisher("b", &["model-b"]));
        store.upsert(publisher("ab", &["model-a", "model-b"]));
        store.publish_now();
        let blocks = stored(None, &chain(&[1, 2]));
        assert_eq!(
            store.drive(first, 0, batch(1), &blocks),
            BatchOutcome::Applied
        );
        let told = |models: &[&str]| {
            let summary = store.kv().summary(&named(models));
            (summary.indexes, summary.lanes, summary.live, summary.blocks)
        };
        assert_eq!(told(&[]), (2, 3, 1, 2));
        assert_eq!(told(&["model-a"]), (1, 2, 1, 2));
        assert_eq!(told(&["model-b"]), (1, 1, 0, 0), "its second model");
        assert_eq!(told(&["model-b", "model-a", "model-b"]), (2, 3, 1, 2));
        assert_eq!(told(&["model-c"]), (0, 0, 0, 0));
        assert_eq!(told(&["model-c", "model-b"]), (1, 1, 0, 0));
    }

    /// A rank of a data-parallel engine is a row, and so a lane of its own.
    #[test]
    fn a_data_parallel_engines_ranks_are_lanes_of_the_summary() {
        let store = Kept::new();
        store.upsert(ranked("engine", 0, 2));
        let second = store.upsert(ranked("engine", 1, 2)).id();
        store.publish_now();
        assert_eq!(store.drive(second, 1, batch(1), &[]), BatchOutcome::Applied);
        let summary = store.kv().summary(&[]);
        assert_eq!(
            (
                summary.indexes,
                summary.lanes,
                summary.live,
                summary.resyncing
            ),
            (1, 2, 1, 0)
        );
    }

    /// A row that left between the summary's two steps is counted nowhere.
    #[test]
    fn a_row_that_left_between_the_two_steps_is_counted_nowhere() {
        let store = Kept::new();
        let stays = admitted(&store, "stays");
        let leaves = admitted(&store, "leaves");
        assert_eq!(store.drive(stays, 0, batch(1), &[]), BatchOutcome::Applied);
        assert_eq!(store.drive(leaves, 0, batch(1), &[]), BatchOutcome::Applied);
        let (ids, indexes) = store.kv().lanes_of(&[]);
        assert_eq!((ids.len(), indexes), (2, 1));
        store.kv().forget(leaves);
        let summary = store.kv().summed(&ids, &[], indexes);
        assert_eq!((summary.lanes, summary.live), (1, 1));
    }

    /// A row stated anew between the summary's two steps keeps its id, and
    /// its lane is made again under its new first model. The summary reads
    /// that id and finds the new lane. It counts it for its new model
    /// where that one is asked, or for nobody: never for the old model.
    #[test]
    fn a_row_made_again_under_another_model_between_the_two_steps_is_not_summed() {
        // The summary of `asked` over a row stated `m` then `n`, where the
        // row is stated the other way round between the two steps: the
        // same id, and a lane made anew that writes the index of `n`, with
        // a block in it.
        let restated = |asked: &[&str]| {
            let store = Kept::new();
            let moves = store.upsert(publisher("moves", &["m", "n"])).id();
            store.publish_now();
            let stores = |seq: u64| store.admit_through(moves, 0, batch(seq), &mut one_block(seq));
            assert_eq!(stores(1), BatchOutcome::Applied);
            let asked = named(asked);
            let (ids, indexes) = store.kv().lanes_of(&asked);
            assert_eq!((ids.as_slice(), indexes), ([moves].as_slice(), 1));
            assert_eq!(store.upsert(publisher("moves", &["n", "m"])).id(), moves);
            assert_eq!(stores(1), BatchOutcome::Applied);
            let summary = store.kv().summed(&ids, &asked, indexes);
            (summary.lanes, summary.live, summary.blocks)
        };
        assert_eq!(restated(&["m"]), (0, 0, 0), "never for the old model");
        assert_eq!(restated(&["m", "n"]), (1, 1, 1), "for its new model");
        assert_eq!(restated(&[]), (1, 1, 1), "for every index");
    }

    /// The summary takes no lane's lock under the table's. While a batch's
    /// body holds one lane, the summary waits for that lane. A read of a
    /// model's block size and of another row's cursor answers meanwhile:
    /// each takes the table's lock.
    #[test]
    fn the_summary_waits_for_a_lane_with_the_tables_lock_free() {
        let store = Kept::new();
        let busy = admitted(&store, "busy");
        let other = admitted(&store, "other");
        assert_eq!(store.drive(other, 0, batch(1), &[]), BatchOutcome::Applied);
        store.set_block_size(MODEL, 16);
        let store = &store;
        std::thread::scope(|scope| {
            // A batch's body holds the busy row's lane until the case lets go.
            let (entered, enters) = mpsc::channel();
            let (release, released) = mpsc::channel::<()>();
            scope.spawn(move || {
                store.admit_through(busy, 0, batch(1), &mut |_| {
                    let _ = entered.send(());
                    let _ = released.recv();
                })
            });
            enters.recv_timeout(PATIENCE).expect("the body runs");
            let (summed, sums) = mpsc::channel();
            scope.spawn(move || summed.send(store.kv().summary(&[])));
            std::thread::sleep(Duration::from_millis(20));
            let (probed, probes) = mpsc::channel();
            scope.spawn(move || probed.send((store.block_size(MODEL), store.cursor(other, 0))));
            let probe = probes.recv_timeout(PATIENCE);
            let waits = sums.try_recv().is_err();
            // The body is let go before any word is judged, so no thread of
            // the scope is left waiting where the case fails.
            let _ = release.send(());
            let (size, cursor) = probe.expect("the table's lock is free while the summary waits");
            assert_eq!(
                (size, cursor.map(|cursor| cursor.applied)),
                (Some(16), Some(1))
            );
            assert!(waits, "the summary waits for the lane");
            let summary = sums.recv_timeout(PATIENCE).expect("the summary ends");
            assert_eq!((summary.lanes, summary.live), (2, 2));
        });
    }

    /// The summary's first step, counted ([`KvTables::lanes_of`]): it makes
    /// its room, then holds the table's lock for one copy. The time told is
    /// the whole step's, so the hold is no longer than it. The tables hold
    /// 4,096 lanes and 16,384, under models of 1,024 rows each.
    ///
    /// Each shape is read with no model named, with one, and with 128, the
    /// most a snapshot names. A model's name is 256 bytes, its longest. Each
    /// runs back to back, and then with a walk over 256 MiB ahead of each
    /// read, which puts the table out of the caches.
    ///
    /// Then the whole summary is timed: behind its first step it finds and
    /// reads a lane at a time.
    #[test]
    #[ignore = "a measurement for the Numbers table, run by name"]
    fn the_first_hold_of_the_tables_lock_by_a_summary_measured() {
        use std::{io::Write as _, time::Instant};

        const PASSES: usize = 25;
        let mut out = std::io::stdout();
        let ballast = vec![1_u8; 256 << 20];
        let walk = || {
            let lines = ballast.iter().step_by(64);
            let sum: u64 = lines.map(|byte| u64::from(*byte)).sum();
            std::hint::black_box(sum);
        };
        let mut told = |what: &str, mut holds: Vec<Duration>| {
            holds.sort_unstable();
            let (median, longest) = (holds[PASSES / 2], holds[PASSES - 1]);
            let (median, longest) = (median.as_micros(), longest.as_micros());
            writeln!(out, "{what}: median {median} us, longest {longest} us").expect("stdout");
        };
        for models in [4_usize, 16] {
            let store = Kept::new();
            for model in 0..models {
                let name = format!("{model:0>256}");
                for row in 0..INDEX_WORKERS {
                    store.upsert(publisher(&format!("{model}/{row}"), &[name.as_str()]));
                }
            }
            let lanes = models * INDEX_WORKERS;
            assert_eq!(store.kv().lanes(), lanes);
            // The first names are the tables' models, and the rest name none.
            let most: Vec<String> = (0..128).map(|model| format!("{model:0>256}")).collect();
            let shapes = [
                ("no model named", &[][..], lanes),
                ("one model named", &most[..1], INDEX_WORKERS),
                ("128 models named", &most[..], lanes),
            ];
            for (label, asked, counted) in shapes {
                for (caches, walked) in [("in", false), ("out of", true)] {
                    let step = || {
                        if walked {
                            walk();
                        }
                        let since = Instant::now();
                        let (ids, _) = store.kv().lanes_of(asked);
                        let hold = since.elapsed();
                        assert_eq!(ids.len(), counted);
                        hold
                    };
                    let holds = (0..PASSES).map(|_| step()).collect();
                    told(
                        &format!("{lanes} lanes, {label}, {caches} the caches, the first step"),
                        holds,
                    );
                }
            }
            let whole = || {
                walk();
                let since = Instant::now();
                let summary = store.kv().summary(&[]);
                let taken = since.elapsed();
                assert_eq!(usize::try_from(summary.lanes), Ok(lanes));
                taken
            };
            let calls = (0..PASSES).map(|_| whole()).collect();
            told(
                &format!("{lanes} lanes, no model named, out of the caches, the whole summary"),
                calls,
            );
        }
    }
}
