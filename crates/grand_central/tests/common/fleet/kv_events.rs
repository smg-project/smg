//! This child module can compare KV events with the controller's tables without exposing
//! the harness's private fields or those of `Probed`.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use kv_index::{compute_content_hash, SequenceHash, StoredBlock};
use parking_lot::Mutex;
use smg_grand_central::engine::WorkerId;
use smg_grpc_client::{
    common_proto::{kv_cache_event::Data, KvEventBatch},
    VllmEngineClient,
};
use smg_worker::kv_events::port::{KvCursor, ResyncReason};
use tokio::sync::watch;

use super::{Harness, Probed, DIAL_TIMEOUT, PROBE_INTERVAL};

const RESYNCS: [ResyncReason; 7] = [
    ResyncReason::OutOfRange,
    ResyncReason::DataLoss,
    ResyncReason::StreamAborted,
    ResyncReason::SnapshotAbandoned,
    ResyncReason::PublisherRestart,
    ResyncReason::GapCleared,
    ResyncReason::Snapshot,
];

/// Keep the match exhaustive and in [`RESYNCS`] order so a new reason requires an update.
const fn place(reason: ResyncReason) -> usize {
    match reason {
        ResyncReason::OutOfRange => 0,
        ResyncReason::DataLoss => 1,
        ResyncReason::StreamAborted => 2,
        ResyncReason::SnapshotAbandoned => 3,
        ResyncReason::PublisherRestart => 4,
        ResyncReason::GapCleared => 5,
        ResyncReason::Snapshot => 6,
    }
}

const _: () = {
    let mut at = 0;
    while at < RESYNCS.len() {
        assert!(
            place(RESYNCS[at]) == at,
            "a resync reason is out of its place"
        );
        at += 1;
    }
};

/// Compare the listener with the controller's KV tables for one data-parallel rank.
/// Their streams advance independently, so expect agreement only at rest.
#[derive(Clone, Copy, Debug)]
pub struct Heard {
    pub rank: u16,
    /// Last sequence delivered for this rank, or zero if none arrived.
    pub last: u64,
    /// The blocks the stream's events left the engine holding.
    pub held: usize,
    /// The blocks the controller's index holds for the row.
    pub indexed: usize,
    /// The controller's cursor once it has heard from this rank.
    pub cursor: Option<KvCursor>,
}

#[derive(Default)]
pub(super) struct Events {
    rows: Mutex<HashMap<WorkerId, Stream>>,
    refused: Mutex<HashMap<usize, String>>,
    snapshots: AtomicU64,
}

#[derive(Default)]
struct Stream {
    last: u64,
    held: HashSet<SequenceHash>,
    /// The first parentless store starts the prompt head. Extend it only when a store's
    /// parent is the last block in the chain.
    head: Vec<StoredBlock>,
}

enum KvEvent {
    /// Blocks stored in order after `parent`; `None` starts a chain.
    Stored {
        parent: Option<SequenceHash>,
        blocks: Vec<StoredBlock>,
    },
    Removed(Vec<SequenceHash>),
    Cleared,
}

/// This fleet publishes one cache group in one tier. The collector decides which blocks
/// reach the index, so this decoder does no group or tier selection.
fn decode(batch: &KvEventBatch) -> Vec<KvEvent> {
    batch
        .events
        .iter()
        .filter_map(|event| {
            Some(match event.data.as_ref()? {
                Data::Stored(stored) => KvEvent::Stored {
                    parent: stored.parent_block_hash.map(SequenceHash::from),
                    blocks: stored
                        .blocks
                        .iter()
                        .map(|block| StoredBlock {
                            seq_hash: SequenceHash::from(block.block_hash),
                            content_hash: compute_content_hash(&block.token_ids),
                        })
                        .collect(),
                },
                Data::Removed(removed) => KvEvent::Removed(
                    removed
                        .block_hashes
                        .iter()
                        .copied()
                        .map(SequenceHash::from)
                        .collect(),
                ),
                Data::Cleared(_) => KvEvent::Cleared,
            })
        })
        .collect()
}

/// Leave load records to the monitor. Engine streams carry no snapshot chunks. Count
/// relay chunks without applying them because the collector must signal the start of
/// a snapshot to all ranks and this listener does not.
fn keep(engine: &Probed, events: &Events, batch: &KvEventBatch) {
    if batch.load.as_ref().is_some_and(|load| load.load_only) {
        return;
    }
    if batch.snapshot.is_some() {
        events.snapshots.fetch_add(1, Ordering::SeqCst);
        return;
    }
    let rank = u16::try_from(batch.dp_rank.unwrap_or(0)).unwrap_or(u16::MAX);
    let Some(&id) = engine.ids.get(usize::from(rank)) else {
        return;
    };
    let decoded = decode(batch);
    let mut rows = events.rows.lock();
    let row = rows.entry(id).or_default();
    row.last = batch.sequence_number;
    for event in decoded {
        match event {
            KvEvent::Stored { parent, blocks } => {
                if parent == row.head.last().map(|block| block.seq_hash) {
                    row.head.extend(&blocks);
                }
                row.held.extend(blocks.iter().map(|block| block.seq_hash));
            }
            KvEvent::Removed(hashes) => {
                for hash in hashes {
                    row.held.remove(&hash);
                }
            }
            KvEvent::Cleared => row.held.clear(),
        }
    }
}

/// One stream carries all ranks. Retry after one probe interval. On each open, reset
/// the listener's rows because sequence zero replays only what the buffer retains.
/// Reopening after events fall out of the buffer could leave the held set out of step
/// with the controller's index. Fleet tests avoid this case.
async fn subscribe(engine: Probed, events: Arc<Events>, mut stop: watch::Receiver<bool>) {
    loop {
        let opened = tokio::time::timeout(DIAL_TIMEOUT, async {
            let client = VllmEngineClient::connect(&engine.endpoint)
                .await
                .map_err(|error| format!("the dial: {error}"))?;
            client
                .subscribe_kv_events(0)
                .await
                .map_err(|status| format!("the subscription: {status}"))
        })
        .await
        .unwrap_or_else(|_| Err(format!("no stream within {DIAL_TIMEOUT:?}")));
        let refusal = match opened {
            Ok(mut stream) => {
                events.refused.lock().remove(&engine.engine);
                {
                    let mut rows = events.rows.lock();
                    for id in &engine.ids {
                        rows.remove(id);
                    }
                }
                loop {
                    let batch = tokio::select! {
                        batch = stream.message() => batch,
                        _ = stop.wait_for(|stop| *stop) => return,
                    };
                    match batch {
                        Ok(Some(batch)) => keep(&engine, &events, &batch),
                        Ok(None) => break None,
                        Err(status) => break Some(format!("the stream: {status}")),
                    }
                }
            }
            Err(refusal) => Some(refusal),
        };
        if let Some(refusal) = refusal {
            events.refused.lock().insert(engine.engine, refusal);
        }
        tokio::select! {
            () = tokio::time::sleep(PROBE_INTERVAL) => {}
            _ = stop.wait_for(|stop| *stop) => return,
        }
    }
}

impl Harness {
    pub(super) fn subscriber(&mut self, engine: Probed) {
        self.feeds.spawn(subscribe(
            engine,
            Arc::clone(&self.events),
            self.stop_feeds.subscribe(),
        ));
    }

    /// Rank zero's first chain in prompt order, with each block hashed from its token IDs.
    pub fn head(&self, engine: usize) -> Vec<u64> {
        let streams = self.events.rows.lock();
        self.members
            .iter()
            .find(|(_, (of, rank))| *of == engine && *rank == 0)
            .and_then(|(id, _)| streams.get(id))
            .map(|stream| {
                stream
                    .head
                    .iter()
                    .map(|block| block.content_hash.0)
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn heard(&self, engine: usize) -> Vec<Heard> {
        let streams = self.events.rows.lock();
        let mut rows: Vec<Heard> = self
            .members
            .iter()
            .filter(|(_, (of, _))| *of == engine)
            .map(|(id, (_, rank))| {
                let stream = streams.get(id);
                Heard {
                    rank: *rank,
                    last: stream.map_or(0, |stream| stream.last),
                    held: stream.map_or(0, |stream| stream.held.len()),
                    indexed: self.tables.indexed_blocks(*id, *rank),
                    cursor: self.tables.cursor(*id, *rank),
                }
            })
            .collect();
        rows.sort_unstable_by_key(|row| row.rank);
        rows
    }

    /// Last dial, subscription or stream error for this engine, including opening timeouts.
    /// Keep it until the next successful open so a timed-out wait can report why.
    pub fn refused(&self, engine: usize) -> Option<String> {
        self.events.refused.lock().get(&engine).cloned()
    }

    /// Controller resyncs across all engines and reasons.
    pub fn gaps(&self) -> u64 {
        RESYNCS
            .iter()
            .map(|reason| self.tables.resyncs(*reason))
            .sum()
    }

    pub fn snapshot_chunks(&self) -> u64 {
        self.events.snapshots.load(Ordering::SeqCst)
    }
}
