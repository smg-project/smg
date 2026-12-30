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

const RESYNCS: [ResyncReason; 6] = [
    ResyncReason::OutOfRange,
    ResyncReason::DataLoss,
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
        ResyncReason::SnapshotAbandoned => 2,
        ResyncReason::PublisherRestart => 3,
        ResyncReason::GapCleared => 4,
        ResyncReason::Snapshot => 5,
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

#[derive(Clone, Copy, Debug)]
pub struct Heard {
    pub rank: u16,
    pub last: u64,
    pub held: usize,
    pub indexed: usize,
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
    head: Vec<StoredBlock>,
}

enum KvEvent {
    Stored {
        parent: Option<SequenceHash>,
        blocks: Vec<StoredBlock>,
    },
    Removed(Vec<SequenceHash>),
    Cleared,
}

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

/// Count relay chunks without applying them because the collector must signal the start of a
/// snapshot to all ranks and this listener does not.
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

/// On each open, reset the listener's rows because sequence zero replays only what the buffer
/// retains.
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

    pub fn refused(&self, engine: usize) -> Option<String> {
        self.events.refused.lock().get(&engine).cloned()
    }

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
