#[cfg(feature = "controller")]
use std::sync::atomic::Ordering;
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

mod concurrent_recovery;
mod memory_reclaim;
mod new_life;
mod reference;

const MODEL: &str = "m";

impl KvTables {
    pub(in crate::worker_host) fn lanes(&self) -> usize {
        self.table.lock().lanes.len()
    }

    pub(in crate::worker_host) fn holds_lane(&self, id: WorkerId, rank: u16) -> bool {
        self.lane(id, Some(rank)).is_some()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn drop_block_size_shard_before_epoch_bump(&self, model: &str) {
        let epoch = self.block_sizes_epoch();
        self.forget_block_size(model);
        assert_eq!(
            self.block_sizes_epoch(),
            epoch.wrapping_add(1),
            "forget_block_size should remove the model and advance block_sizes_epoch"
        );
        self.block_sizes_epoch.store(epoch, Ordering::Release);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn finish_block_size_epoch_bump(&self) {
        self.block_sizes_epoch.fetch_add(1, Ordering::Release);
    }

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

    fn indexes(&self) -> usize {
        self.table.lock().indexes.len()
    }

    fn held_blocks(&self, model: &str) -> usize {
        let table = self.table.lock();
        table
            .indexes
            .get(model)
            .map_or(0, |held| held.index.chain.current_size())
    }

    pub(in crate::worker_host) fn locked<T>(&self, body: impl FnOnce() -> T) -> T {
        let _table = self.table.lock();
        body()
    }
}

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

    fn unindexed_rows(&self) -> usize {
        let (_, rows) = self.store.all_rows();
        let asking = rows
            .iter()
            .filter(|row| indexed_under(row).is_some())
            .count();
        asking.saturating_sub(self.tables.lanes())
    }
}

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
    store.upsert(publisher(key, &[MODEL])).id()
}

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

#[derive(Clone, Debug)]
enum Event {
    Stored {
        parent: Option<SequenceHash>,
        blocks: Vec<StoredBlock>,
    },
    Removed(Vec<SequenceHash>),
    Cleared,
}

trait Written {
    fn stored(
        &mut self,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
    ) -> Result<(), ApplyError>;
    fn removed(&mut self, hashes: &[SequenceHash]);
    fn cleared(&mut self);
}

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

/// A store under a parent the worker does not hold starts a chain of its own, as an engine's first
/// stores behind lost history do.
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

fn header(facts: BatchFacts, events: &[Event]) -> BatchFacts {
    let clears = facts.clears || events.iter().any(|e| matches!(e, Event::Cleared));
    BatchFacts { clears, ..facts }
}

trait Drive {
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
    let evicted = vec![Event::Removed(vec![long[2].seq_hash])];
    assert_eq!(store.drive(a, 0, batch(2), &evicted), BatchOutcome::Applied);
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3, 4]),
        BTreeMap::from([(a, 2), (b, 2)])
    );
    assert_eq!(store.indexed_blocks(a, 0), 3);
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
    let stranger = WorkerId(9);
    assert_eq!(
        store.drive(stranger, 0, batch(1), &stored(None, &blocks)),
        BatchOutcome::Skipped
    );
    assert_eq!(store.cursor(stranger, 0), None);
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
    let two = store.upsert(publisher("two", &["first", "second"])).id();
    store.drive(two, 0, batch(1), &stored(None, &blocks));
    assert_eq!(held(&store, "first", &[1, 2]), BTreeMap::from([(two, 2)]));
    assert_eq!(held(&store, "second", &[1, 2]), BTreeMap::new());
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

fn write_lent(lane: &mut LaneWriter<'_>, blocks: &[StoredBlock]) {
    let mut map = std::mem::take(lane.map());
    let placed = lane.stored(blocks, None, &mut map);
    *lane.map() = map;
    placed.expect("stored");
}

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
    let (restarted, held) = lent(5, true);
    assert_eq!(held, 0);
    assert_ne!(restarted, resynced);
    store.removed(a);
    let (gone, held) = lent(1, false);
    assert_eq!(held, 0);
    assert_ne!(gone, restarted);
}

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
    assert_ne!(read(), old);
}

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

#[test]
fn rows_apply_at_once_beside_a_reader() {
    const ROWS: usize = 4;
    const BATCHES: u64 = 400;
    let store = Kept::new();
    let ids: Vec<WorkerId> = (0..ROWS)
        .map(|n| admitted(&store, &format!("w{n}")))
        .collect();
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
    assert_eq!(
        (store.kv().indexes(), store.kv().held_blocks("first")),
        (1, 0)
    );
    assert_eq!(store.kv().held_blocks("second"), 0);
}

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
    assert_eq!(
        store.drive(ranks[2], 2, batch(3), &stored(None, &old[..1])),
        BatchOutcome::Applied
    );
    assert_eq!(store.indexed_blocks(ranks[2], 2), 1);
}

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

#[test]
fn the_count_of_block_size_changes_moves_only_where_a_size_is_set_or_dropped() {
    let tables = KvTables::default();
    let moves = || tables.block_sizes_epoch();
    tables.set_block_size("m", 32);
    assert_eq!(moves(), 1, "a size set");
    tables.set_block_size("m", 16);
    assert_eq!(moves(), 1, "the setter only raises");
    tables.forget_block_size("other");
    assert_eq!(moves(), 1, "a model with no size of record drops none");
    tables.forget_block_size("m");
    assert_eq!(moves(), 2, "a size dropped");
}

#[cfg(feature = "controller")]
#[test]
fn block_sizes_and_its_epoch_are_read_under_one_lock() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Barrier,
    };

    let tables = KvTables::default();
    let start = Barrier::new(2);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for _ in 0..5_000 {
                tables.set_block_size("m", 64);
                tables.forget_block_size("m");
            }
            done.store(true, Ordering::Release);
        });
        start.wait();
        for read in 0..50_000 {
            let (epoch, sizes) = tables.block_sizes();
            let expected = if epoch % 2 == 1 {
                vec![("m".to_owned(), 64)]
            } else {
                Vec::new()
            };
            assert_eq!(sizes, expected, "epoch {epoch} disagreed with sizes");
            if done.load(Ordering::Acquire) && read >= 100 {
                break;
            }
        }
    });
}

#[test]
fn block_size_reads_without_taking_the_table_lock() {
    use std::{sync::mpsc, time::Duration};

    let tables = KvTables::default();
    tables.set_block_size("m", 256);
    let held = tables.table.lock();
    let (tx, rx) = mpsc::channel();
    let found = std::thread::scope(|scope| {
        scope.spawn(|| {
            let _ = tx.send((tables.block_size("m"), tables.block_size("other")));
        });
        let found = rx.recv_timeout(Duration::from_secs(1));
        drop(held);
        found
    });
    assert_eq!(
        found,
        Ok((Some(256), None)),
        "first block_size lookup after set must read without taking the table lock"
    );

    tables.forget_block_size("m");
    let held = tables.table.lock();
    let (tx, rx) = mpsc::channel();
    let cleared = std::thread::scope(|scope| {
        scope.spawn(|| {
            let _ = tx.send(tables.block_size("m"));
        });
        let cleared = rx.recv_timeout(Duration::from_secs(1));
        drop(held);
        cleared
    });
    assert_eq!(
        cleared,
        Ok(None),
        "first block_size lookup after forget must read without taking the table lock"
    );
}

#[cfg(feature = "controller")]
#[test]
fn block_size_record_generation_advances_across_forget_and_restore() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Barrier,
    };

    let tables = KvTables::default();
    assert!(!tables.has_block_sizes());
    tables.set_block_size("m", 256);
    assert!(tables.has_block_sizes());
    let first = tables.block_size_entry("m").expect("recorded");
    assert_eq!(first.1, 256);
    tables.forget_block_size("m");
    assert!(!tables.has_block_sizes());
    assert_eq!(tables.block_size_entry("m"), None);
    tables.set_block_size("m", 256);
    let second = tables.block_size_entry("m").expect("restored");
    assert_eq!(second.1, 256);
    assert!(second.2 > first.2, "restore must advance generation");

    let start = Barrier::new(2);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for _ in 0..5_000 {
                tables.set_block_size("c", 64);
                tables.forget_block_size("c");
            }
            done.store(true, Ordering::Release);
        });
        start.wait();
        let mut last_rev = 0;
        for read in 0..50_000 {
            if let Some((_, size, rev)) = tables.block_size_entry("c") {
                assert_eq!(size, 64);
                assert!(rev >= last_rev, "generation moved backwards");
                last_rev = rev;
            }
            if done.load(Ordering::Acquire) && read >= 100 {
                break;
            }
        }
    });
}

#[test]
fn a_cached_lane_refuses_admission_as_soon_as_forget_retires_it() {
    let store = Kept::new();
    let row = publishing(&store, "w", 0);
    let mut cached = None;
    let mut called = false;
    assert_eq!(
        store
            .kv()
            .admit_through_cached(row, 0, &mut cached, batch(1), &mut |lane| {
                called = true;
                one_block(1)(lane);
            }),
        BatchOutcome::Applied
    );
    assert!(called);
    assert!(cached.is_some());

    let lane = Arc::clone(&cached.as_ref().expect("cached lane").lane);
    let kv = store.kv();
    let retired_while_locked = std::thread::scope(|scope| {
        let guard = lane.lock();
        let forgetting = scope.spawn(|| kv.forget(row));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let unlinked = kv
                .table
                .try_lock()
                .is_some_and(|table| !table.lanes.contains_key(&row));
            if unlinked {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "forget never unlinked the row while lane lock was held"
            );
            std::thread::yield_now();
        }
        let retired = lane.is_retired();
        drop(guard);
        forgetting.join().expect("forget completed");
        retired
    });
    assert!(
        retired_while_locked,
        "forget must retire the slot under the table lock before waiting on the lane lock"
    );

    let mut called_after_retire = false;
    assert_eq!(
        kv.admit_through_cached(row, 0, &mut cached, batch(2), &mut |_| {
            called_after_retire = true;
        }),
        BatchOutcome::Skipped
    );
    assert!(!called_after_retire);
    assert!(cached.is_none());
}

#[test]
fn a_retired_cached_lane_refuses_admission_even_while_held_is_still_populated() {
    let store = Kept::new();
    let row = publishing(&store, "w1", 0);
    let mut cached = None;
    assert_eq!(
        store
            .kv()
            .admit_through_cached(row, 0, &mut cached, batch(1), &mut one_block(1)),
        BatchOutcome::Applied
    );
    let entry = cached.as_ref().expect("cached lane");
    // Retire the lane without draining `held`, modeling the window between
    // `forget` unlinking the row and acquiring the lane lock to clear it.
    entry.lane.retire();
    assert!(
        entry.lane.lock().held.is_some(),
        "held state is still present"
    );
    let mut called = false;
    assert_eq!(
        store
            .kv()
            .admit_through_cached(row, 0, &mut cached, batch(2), &mut |_| {
                called = true;
            }),
        BatchOutcome::Skipped
    );
    assert!(!called);
    assert!(cached.is_none());
}

fn publishing(store: &Kept, key: &str, rank: u16) -> WorkerId {
    let facts = WorkerFacts {
        dp_rank: rank,
        ..publisher(key, &[MODEL])
    };
    store.upsert(facts).id()
}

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

#[cfg(feature = "controller")]
mod summary {
    use std::{sync::mpsc, time::Duration};

    use super::{super::KvSummary, *};

    const PATIENCE: Duration = Duration::from_secs(10);

    fn named(models: &[&str]) -> Vec<String> {
        models.iter().map(ToString::to_string).collect()
    }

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
        assert_eq!(
            store.drive(asks, 0, batch(1), &blocks),
            BatchOutcome::Applied
        );
        assert_eq!(store.drive(asks, 0, batch(3), &[]), gap(2, 3));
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

    #[test]
    fn the_summary_tells_the_indexes_of_the_models_named() {
        let store = Kept::new();
        let first = store.upsert(publisher("a", &["model-a"])).id();
        store.upsert(publisher("b", &["model-b"]));
        store.upsert(publisher("ab", &["model-a", "model-b"]));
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

    #[test]
    fn a_data_parallel_engines_ranks_are_lanes_of_the_summary() {
        let store = Kept::new();
        store.upsert(ranked("engine", 0, 2));
        let second = store.upsert(ranked("engine", 1, 2)).id();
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

    #[test]
    fn a_row_made_again_under_another_model_between_the_two_steps_is_not_summed() {
        let restated = |asked: &[&str]| {
            let store = Kept::new();
            let moves = store.upsert(publisher("moves", &["m", "n"])).id();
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

    #[test]
    fn the_summary_waits_for_a_lane_with_the_tables_lock_free() {
        let store = Kept::new();
        let busy = admitted(&store, "busy");
        let other = admitted(&store, "other");
        assert_eq!(store.drive(other, 0, batch(1), &[]), BatchOutcome::Applied);
        store.set_block_size(MODEL, 16);
        let store = &store;
        std::thread::scope(|scope| {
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

#[test]
fn pick_shard_follows_band_and_least_loaded_order() {
    let live_with = |counts: [usize; super::INDEX_SHARDS]| {
        let mut live = [0u64; INDEX_WORKERS / 64];
        for (shard, count) in counts.into_iter().enumerate() {
            let base = shard * super::WORDS_PER_SHARD;
            let lo = count.min(64);
            let hi = count.saturating_sub(64);
            live[base] = if lo == 64 { u64::MAX } else { (1u64 << lo) - 1 };
            live[base + 1] = if hi == 64 { u64::MAX } else { (1u64 << hi) - 1 };
        }
        live
    };
    let cases = [
        ([0; 8], Some(0)),
        ([7, 0, 0, 0, 0, 0, 0, 0], Some(0)),
        ([8, 0, 0, 0, 0, 0, 0, 0], Some(1)),
        ([8, 8, 8, 7, 0, 0, 0, 0], Some(3)),
        ([8; 8], Some(0)),
        ([9, 8, 8, 8, 8, 8, 8, 8], Some(1)),
        ([128, 128, 128, 128, 128, 127, 128, 128], Some(5)),
        ([128; 8], None),
    ];
    for (counts, expected) in cases {
        assert_eq!(
            super::pick_shard(&live_with(counts)),
            expected,
            "{counts:?}"
        );
    }
}

#[test]
fn dense_sharded_tracks_nonempty_and_shard_gens() {
    let sharded = super::Index::new().chain;
    let w0 = sharded.intern_worker("w0").expect("w0");
    let mut map = ChainBlockMap::new();
    let blk = |h: u64| StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: ContentHash(h),
    };
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (0, false));

    sharded.apply_removed(w0, &[SequenceHash(9)], &mut map);
    sharded.apply_cleared(w0, &mut map);
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (0, false));

    sharded
        .apply_stored(w0, &[], None, &mut map)
        .expect("empty store");
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (0, false));

    sharded
        .apply_stored(w0, &[blk(1)], None, &mut map)
        .expect("first store");
    assert!(!sharded.is_empty());
    assert_eq!(
        sharded.shard_gen(0),
        (1, false),
        "first store advances shard_gen"
    );

    sharded
        .apply_stored(w0, &[blk(2)], None, &mut map)
        .expect("second store");
    assert_eq!(sharded.shard_gen(0), (2, false));

    // Ignored removal on a populated lane leaves shard_gen unchanged.
    sharded.apply_removed(w0, &[SequenceHash(999)], &mut map);
    assert_eq!(sharded.shard_gen(0), (2, false));

    sharded.apply_removed(w0, &[SequenceHash(2)], &mut map);
    assert!(!sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (3, false));

    // Removing the last block leaves an empty map with retained capacity; clearing it must drop
    // that allocation without advancing shard_gen.
    sharded.apply_removed(w0, &[SequenceHash(1)], &mut map);
    assert!(sharded.is_empty());
    assert!(map.is_empty() && map.capacity() > 0);
    assert_eq!(sharded.shard_gen(0), (4, false));
    sharded.apply_cleared(w0, &mut map);
    assert!(sharded.is_empty());
    assert_eq!(map.capacity(), 0, "clear frees drained map storage");
    assert_eq!(sharded.shard_gen(0), (4, false));
    assert_eq!(sharded.shard_gen(1), (0, false));

    let refused = sharded.apply_stored(w0, &[blk(3)], Some(SequenceHash(7)), &mut map);
    assert!(matches!(refused, Err(ApplyError::WorkerNotTracked)));
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (4, false));

    let id0 = super::to_sharded(w0).expect("sharded id");
    sharded.bump_gen(id0, || {
        assert!(sharded.is_empty(), "empty until credited");
        assert_eq!(sharded.shard_gen(0), (4, true));
        sharded
            .index
            .apply_stored(id0, &[blk(6)], None, &mut map)
            .expect("credit inside op");
        assert!(!sharded.is_empty(), "nonempty once credited");
    });
    assert!(!sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (5, false));
    sharded.apply_cleared(w0, &mut map);
    assert!(sharded.is_empty());
    assert_eq!(map.capacity(), 0);
    assert_eq!(sharded.shard_gen(0), (6, false));

    let mut w8 = 0;
    for at in 1..=8 {
        w8 = sharded.intern_worker(&format!("w{at}")).expect("interned");
    }
    assert!((128..256).contains(&w8), "the ninth worker opens shard 1");
    let mut map8 = ChainBlockMap::new();
    for hash in [4, 5] {
        sharded
            .apply_stored(w8, &[blk(hash)], None, &mut map8)
            .expect("shard 1 store");
    }
    let ((g0, b0), (g1, b1)) = (sharded.shard_gen(0), sharded.shard_gen(1));
    assert!(!b0 && !b1);
    assert_eq!(g1, 2, "first and second stores each advance shard 1 once");
    let id8 = super::to_sharded(w8).expect("sharded id");
    sharded.bump_gen(id8, || {
        assert_eq!(sharded.shard_gen(1), (g1, true));
        sharded.bump_gen(id8, || assert_eq!(sharded.shard_gen(1), (g1, true)));
        assert_eq!(
            sharded.shard_gen(1),
            (g1 + 1, true),
            "still busy while outer writer holds guard"
        );
    });
    assert_eq!(sharded.shard_gen(1), (g1 + 2, false));
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        sharded.bump_gen(id8, || panic!("simulated op failure"));
    }));
    assert!(unwound.is_err());
    assert_eq!(sharded.shard_gen(1), (g1 + 3, false));
    assert_eq!(sharded.shard_gen(0), (g0, false));
}
