use std::{
    collections::{BTreeMap, HashSet},
    mem,
    sync::Arc,
};

use kv_index::{
    salt::{content_hash_with_seed, namespace_seed},
    ContentHash,
};
use openai_protocol::worker::ConnectionMode;
use parking_lot::Mutex;
use smg_worker::{
    common_proto::{
        kv_cache_event::Data, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared,
        KvCacheEvent, KvEventBatch, KvSnapshotChunk,
    },
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    kv_events::{port::KvCursor, KvEventCollector},
    registry::{self, Generation, WorkerRegistry},
};
use tokio::task::JoinSet;

use super::{Ask, KvFeed, Waiting};
use crate::{
    engine::view::WorkerId,
    worker_host::{kv_tables::KvSummary, KvHost, KvTables, Members, Objects},
};

mod partitions;
mod stream_recovery;

pub(super) const BLOCK_SIZE: u32 = 4;

type AfterDesiredHook = (String, Box<dyn FnOnce() + Send>);

static AFTER_DESIRED_READ: Mutex<Option<AfterDesiredHook>> = Mutex::new(None);

pub(super) fn after_desired_read(url: &str) {
    let hook = {
        let mut slot = AFTER_DESIRED_READ.lock();
        match slot.as_ref() {
            Some((target, _)) if target == url => slot.take().map(|(_, hook)| hook),
            _ => None,
        }
    };
    if let Some(hook) = hook {
        hook();
    }
}

pub(crate) struct AfterDesiredGuard(String);

impl Drop for AfterDesiredGuard {
    fn drop(&mut self) {
        let mut slot = AFTER_DESIRED_READ.lock();
        if slot.as_ref().is_some_and(|(target, _)| *target == self.0) {
            slot.take();
        }
    }
}

impl<G: Generation> KvFeed<G> {
    pub(crate) fn on_after_desired_read(
        url: &str,
        hook: impl FnOnce() + Send + 'static,
    ) -> AfterDesiredGuard {
        *AFTER_DESIRED_READ.lock() = Some((url.to_owned(), Box::new(hook)));
        AfterDesiredGuard(url.to_owned())
    }

    pub(crate) fn with_host(objects: Arc<Objects<G>>) -> (Self, Arc<KvHost<G>>) {
        let registry = Arc::clone(objects.registry());
        let host = Arc::new(KvHost::new(Arc::clone(&objects)));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        (
            Self {
                collector,
                registry,
                objects,
                loads: Arc::default(),
            },
            host,
        )
    }

    pub(crate) fn collector(&self) -> &Arc<KvEventCollector<KvHost<G>>> {
        &self.collector
    }

    pub(crate) async fn reconcile_signals_for_test(&self, told: &mut HashSet<String>) {
        let mut waiting = Waiting::default();
        self.reconcile_signals(told, &mut waiting);
        self.apply_all(waiting).await;
    }

    /// The pass over the signals, then `events` as [`Self::run`] reads them, with what waits applied
    /// behind each.
    pub(crate) async fn reconcile_signals_before_events_for_test(
        &self,
        told: &mut HashSet<String>,
        events: Vec<(registry::WorkerId, Arc<dyn Worker>)>,
    ) {
        let mut waiting = Waiting::default();
        self.reconcile_signals(told, &mut waiting);
        for (id, worker) in events {
            told.insert(worker.url().to_owned());
            self.note(&mut waiting, id, worker, Ask::Told);
            self.apply_all(mem::take(&mut waiting)).await;
        }
    }

    async fn apply_all(&self, waiting: Waiting) {
        for changes in waiting.changes.into_values() {
            self.apply(changes).await;
        }
    }

    pub(crate) async fn reconcile_for_test(
        &self,
        told: &mut HashSet<String>,
        removals: &mut JoinSet<()>,
    ) {
        let mut waiting = Waiting::default();
        self.reconcile(told, removals, &mut waiting);
        self.apply_all(waiting).await;
    }
}

#[test]
fn a_reset_that_waits_outlives_later_changes_of_its_worker() {
    let worker: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::new("grpc://127.0.0.1:1").build());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let id = registry.register(Arc::clone(&worker)).expect("the worker");
    let feed = KvFeed::new(Arc::new(Objects::new(registry)));
    let mut waiting = Waiting::default();
    for ask in [Ask::Told, Ask::Reset, Ask::Signals, Ask::Told] {
        feed.note(&mut waiting, id.clone(), Arc::clone(&worker), ask);
    }
    let changes: Vec<_> = waiting
        .changes
        .into_values()
        .flat_map(BTreeMap::into_values)
        .collect();
    assert_eq!(changes.len(), 1, "one change waits for one worker");
    assert!(changes[0].ask == Ask::Reset);
}

#[test]
fn a_pass_over_an_engines_ranks_queues_the_engine_once() {
    const ENGINE: &str = "grpc://127.0.0.1:1";
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    for rank in 0..4 {
        let worker = <BasicWorkerBuilder>::new(ENGINE)
            .dp_config(rank, 4)
            .connection_mode(ConnectionMode::Grpc)
            .build();
        registry.register(Arc::new(worker)).expect("the rank");
    }
    let feed = KvFeed::new(Arc::new(Objects::new(registry)));
    let mut waiting = Waiting::default();
    let mut told = HashSet::new();
    feed.reconcile(&mut told, &mut JoinSet::new(), &mut waiting);
    feed.reconcile_signals(&mut told, &mut waiting);
    assert_eq!(waiting.ready, [ENGINE]);
    assert_eq!(
        waiting.changes[ENGINE].len(),
        4,
        "a change waits for each rank"
    );
}

pub(super) fn block_tokens(id: u32) -> [u32; BLOCK_SIZE as usize] {
    [id, id + 1_000, id + 2_000, id + 3_000]
}

pub(super) fn content_hash(id: u32) -> ContentHash {
    content_hash_with_seed(&block_tokens(id), namespace_seed(None, None))
}

pub(super) fn kv_block(block_hash: i64, id: u32) -> KvBlock {
    KvBlock {
        block_hash,
        block_size: BLOCK_SIZE as i32,
        token_ids: block_tokens(id).to_vec(),
        ..KvBlock::default()
    }
}

pub(super) fn stored_event(parent: Option<i64>, blocks: Vec<KvBlock>) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(Data::Stored(KvBlocksStored {
            parent_block_hash: parent,
            blocks,
            ..KvBlocksStored::default()
        })),
        ..KvCacheEvent::default()
    }
}

pub(super) fn removed_event(block_hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(Data::Removed(KvBlocksRemoved {
            block_hashes: block_hashes.to_vec(),
            ..KvBlocksRemoved::default()
        })),
        ..KvCacheEvent::default()
    }
}

pub(super) fn live_batch(sequence_number: u64, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number,
        events,
        ..KvEventBatch::default()
    }
}

pub(super) fn snapshot_batch(
    sequence_number: u64,
    chunk: KvSnapshotChunk,
    stored_events: Vec<KvCacheEvent>,
) -> KvEventBatch {
    let mut events = Vec::with_capacity(stored_events.len() + usize::from(chunk.index == 0));
    if chunk.index == 0 {
        events.push(KvCacheEvent {
            event_id: 0,
            data: Some(Data::Cleared(KvCacheCleared::default())),
        });
    }
    events.extend(stored_events);
    KvEventBatch {
        sequence_number,
        events,
        snapshot: Some(chunk),
        ..KvEventBatch::default()
    }
}

pub(super) async fn wait_applied(tables: &KvTables, row: WorkerId, target_seq: u64) {
    // After the active stream opens, in-process tonic items drain without timer waits.
    for _ in 0..1_024 {
        if tables.cursor(row, 0).map(|cursor| cursor.applied) == Some(target_seq) {
            return;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        tables.cursor(row, 0).map(|cursor| cursor.applied),
        Some(target_seq),
        "cursor never reached sequence {target_seq}"
    );
}

pub(super) fn assert_lane_state(
    tables: &KvTables,
    row: WorkerId,
    applied: u64,
    blocks: usize,
    degraded: bool,
) {
    let (live, resyncing) = if degraded { (0, 1) } else { (1, 0) };
    let expected_blocks = u64::try_from(blocks).unwrap_or(u64::MAX);
    assert_eq!(
        tables.cursor(row, 0),
        Some(KvCursor {
            applied,
            replay_pending: false,
            degraded,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(tables.lane_metrics().get(&row), Some(&(blocks, degraded)));
    assert_eq!(
        tables.summary(&[]),
        KvSummary {
            blocks: expected_blocks,
            lanes: 1,
            live,
            resyncing,
            indexes: 1,
        }
    );
}
