use std::{collections::BTreeMap, sync::Arc};

use kv_index::{
    chain_prefix_hash, salt::namespaced_request_content_hashes, Cap, ContentHash, SequenceHash,
    WorkerGroups,
};
use smg_worker::{
    common_proto::{
        kv_cache_event::Data, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared,
        KvCacheEvent, KvEventBatch, KvSnapshotChunk,
    },
    kv_events::{
        batch_facts,
        port::{BatchOutcome, KvCursor, KvEventSink, ResyncReason},
        KvEventHost,
    },
    registry::WorkerRegistry,
};

use super::{KvTables, ModelIndex, MODEL};
#[cfg(feature = "controller")]
use crate::engine::overlap::deepest_within_groups;
use crate::{
    engine::view::WorkerId,
    store::{MemoryStore, Registrant, Signals, WorkerFacts},
    worker_host::{KvAdapter, KvHost, Members, Objects},
};

const BLOCK_SIZE: usize = 4;
const WINDOW_TOKENS: u32 = 8;
const ENGINE_URL: &str = "http://w0:8000";

const NS_A: (Option<&str>, Option<&str>) = (Some("lora-a"), Some("salt-1"));
const NS_B: (Option<&str>, Option<&str>) = (Some("lora-b"), Some("salt-1"));
const NS_C: (Option<&str>, Option<&str>) = (Some("lora-a"), Some("salt-2"));
const NS_PLAIN: (Option<&str>, Option<&str>) = (None, None);

fn tokens_for(block_id: u32) -> [u32; BLOCK_SIZE] {
    [
        block_id * 16 + 1,
        block_id * 16 + 2,
        block_id * 16 + 3,
        block_id * 16 + 4,
    ]
}

fn prompt_hashes(block_ids: &[u32], ns: (Option<&str>, Option<&str>)) -> Vec<u64> {
    let tokens: Vec<u32> = block_ids.iter().flat_map(|&id| tokens_for(id)).collect();
    namespaced_request_content_hashes(&tokens, BLOCK_SIZE, ns.0, ns.1)
        .into_iter()
        .map(|hash| hash.0)
        .collect()
}

fn chain_prefixes(hashes: &[u64]) -> Vec<SequenceHash> {
    let mut prefixes = Vec::with_capacity(hashes.len());
    for &hash in hashes {
        let prefix = prefixes.last().map_or(SequenceHash(hash), |&last| {
            chain_prefix_hash(last, ContentHash(hash))
        });
        prefixes.push(prefix);
    }
    prefixes
}

fn kv_block(block_hash: i64, block_id: Option<u32>) -> KvBlock {
    KvBlock {
        block_hash,
        token_ids: block_id.map_or_else(Vec::new, |id| tokens_for(id).to_vec()),
        block_size: BLOCK_SIZE as i32,
        ..KvBlock::default()
    }
}

fn full_store(
    parent: Option<i64>,
    blocks: &[(i64, u32)],
    ns: (Option<&str>, Option<&str>),
) -> Data {
    Data::Stored(KvBlocksStored {
        blocks: blocks
            .iter()
            .map(|&(hash, id)| kv_block(hash, Some(id)))
            .collect(),
        parent_block_hash: parent,
        group_idx: Some(0),
        kv_cache_spec_kind: Some("full_attention".into()),
        lora_name: ns.0.map(str::to_owned),
        cache_salt: ns.1.map(str::to_owned),
        ..KvBlocksStored::default()
    })
}

fn window_store(group: u32, window: u32, hashes: &[i64]) -> Data {
    Data::Stored(KvBlocksStored {
        blocks: hashes.iter().map(|&hash| kv_block(hash, None)).collect(),
        group_idx: Some(group),
        kv_cache_spec_kind: Some("sliding_window".into()),
        kv_cache_spec_sliding_window: Some(window),
        ..KvBlocksStored::default()
    })
}

fn state_store(group: u32, hashes: &[i64]) -> Data {
    Data::Stored(KvBlocksStored {
        blocks: hashes.iter().map(|&hash| kv_block(hash, None)).collect(),
        group_idx: Some(group),
        kv_cache_spec_kind: Some("mamba".into()),
        ..KvBlocksStored::default()
    })
}

fn group_remove(group: u32, hashes: &[i64]) -> Data {
    Data::Removed(KvBlocksRemoved {
        block_hashes: hashes.to_vec(),
        group_idx: Some(group),
        ..KvBlocksRemoved::default()
    })
}

fn cleared() -> Data {
    Data::Cleared(KvCacheCleared::default())
}

fn make_batch(
    sequence_number: u64,
    dp_rank: u16,
    snapshot: Option<KvSnapshotChunk>,
    events: impl IntoIterator<Item = Data>,
) -> KvEventBatch {
    KvEventBatch {
        sequence_number,
        dp_rank: Some(i32::from(dp_rank)),
        snapshot,
        events: events
            .into_iter()
            .map(|data| KvCacheEvent {
                data: Some(data),
                ..KvCacheEvent::default()
            })
            .collect(),
        ..KvEventBatch::default()
    }
}

fn snapshot_meta(index: u32, count: u32, blocks: u64) -> KvSnapshotChunk {
    KvSnapshotChunk {
        index,
        count,
        blocks,
        unknown_before: 0,
    }
}

fn rank_facts(key: String, dp_rank: u16, dp_size: u16) -> WorkerFacts {
    WorkerFacts {
        key,
        engine: ENGINE_URL.into(),
        incarnation: 1,
        models: vec![MODEL.into()],
        dp_rank,
        dp_size,
        kv_block_size: Some(BLOCK_SIZE as u32),
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    }
}

struct Rig {
    tables: Arc<KvTables>,
    sink: Arc<KvAdapter>,
    stream: WorkerId,
    ranks: Vec<WorkerId>,
}

impl Rig {
    fn single() -> Self {
        Self::ranked(1)
    }

    fn ranked(dp_size: u16) -> Self {
        let store = Arc::new(MemoryStore::new());
        let tables = Arc::new(KvTables::default());
        let objects = Arc::new(
            Objects::new(Arc::new(WorkerRegistry::<Members>::new()))
                .with_kv_tables(Arc::clone(&tables)),
        );
        let mut ranks = Vec::with_capacity(usize::from(dp_size));
        for rank in 0..dp_size {
            let key = if rank == 0 {
                ENGINE_URL.to_owned()
            } else {
                format!("{ENGINE_URL}#{rank}")
            };
            let id = objects
                .upsert(&store, rank_facts(key, rank, dp_size), Registrant::Control)
                .expect("row upsert")
                .id();
            ranks.push(id);
        }
        let host = KvHost::new(Arc::clone(&objects));
        let worker = objects
            .registry()
            .get_by_url(ENGINE_URL)
            .expect("rank 0 worker");
        let (sink, stream) = host
            .open(host.enroll(&worker, MODEL), &worker, MODEL)
            .expect("rank 0 feed");
        assert_eq!(stream, ranks[0]);
        Self {
            tables,
            sink,
            stream,
            ranks,
        }
    }

    fn admit(&self, rank: u16, batch: &KvEventBatch) -> BatchOutcome {
        self.sink
            .admit(self.stream, rank, batch_facts(batch), batch)
    }

    fn cursor(&self, rank: u16) -> Option<KvCursor> {
        self.tables.cursor(self.ranks[usize::from(rank)], rank)
    }

    fn indexed_blocks(&self, rank: u16) -> usize {
        self.tables
            .indexed_blocks(self.ranks[usize::from(rank)], rank)
    }

    fn raw_overlaps(&self, hashes: &[u64]) -> BTreeMap<WorkerId, u32> {
        self.tables.overlaps(MODEL, hashes).into_iter().collect()
    }

    fn worker_view(&self, row: WorkerId) -> Option<Arc<WorkerGroups>> {
        let (index, lane) = {
            let table = self.tables.table.lock();
            let ModelIndex { index, .. } = table.indexes.get(MODEL)?;
            let entry = table.lanes.get(&row)?;
            (Arc::clone(index), Arc::clone(&entry.lane))
        };
        let worker = lane.lock().held.as_ref()?.worker;
        index.groups.get(worker)
    }

    fn group_retained_total(&self) -> usize {
        let index = {
            let table = self.tables.table.lock();
            table.indexes.get(MODEL).map(|m| Arc::clone(&m.index))
        };
        let total = index.map_or(0, |index| index.groups.retained_blocks());
        #[cfg(feature = "controller")]
        if let Some(lent) = self.tables.lend(MODEL) {
            assert_eq!(lent.chain().1.retained_blocks(), total);
        }
        total
    }

    fn capped_overlap(&self, row: WorkerId, hashes: &[u64]) -> Cap {
        let raw = self.raw_overlaps(hashes).get(&row).copied().unwrap_or(0);
        let prefixes = chain_prefixes(hashes);
        let view = self
            .worker_view(row)
            .expect("hybrid group view should exist for worker");
        assert!(view.is_complete(), "hybrid group view should be complete");
        let cap = view.cap(&prefixes, raw, BLOCK_SIZE);
        #[cfg(feature = "controller")]
        {
            let lent = self.tables.lend(MODEL).expect("model index should be lent");
            let (chain, groups) = lent.chain();
            let worker = lent
                .number_of(row)
                .expect("worker should have an index number");
            let word = (worker as usize) / 64;
            let mut within = vec![0u64; word + 1];
            within[word] = 1u64 << (worker % 64);
            let mut kept = Vec::new();
            deepest_within_groups(
                chain,
                groups,
                hashes,
                BLOCK_SIZE as u32,
                &within,
                8,
                &mut |_| 0,
                &mut kept,
            );
            let routed = kept
                .iter()
                .find_map(|&(id, depth)| (id == worker).then_some(depth))
                .unwrap_or(0);
            assert_eq!(routed, cap.depth);
        }
        cap
    }
}

#[test]
fn hybrid_group_views_recover_across_gap_replay_and_duplicate_skip() {
    let rig = Rig::single();
    let row = rig.ranks[0];
    let p4 = prompt_hashes(&[1, 2, 3, 4], NS_PLAIN);
    let p5 = prompt_hashes(&[1, 2, 3, 4, 5], NS_PLAIN);
    let p6 = prompt_hashes(&[1, 2, 3, 4, 5, 6], NS_PLAIN);
    let phantom = prompt_hashes(&[6], NS_PLAIN);

    let b1 = make_batch(
        1,
        0,
        None,
        [
            full_store(None, &[(101, 1), (102, 2)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[101, 102]),
            state_store(2, &[101, 102]),
        ],
    );
    let b2 = make_batch(
        2,
        0,
        None,
        [
            full_store(Some(102), &[(103, 3), (104, 4)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[103, 104]),
            state_store(2, &[103, 104]),
        ],
    );
    let b3 = make_batch(
        3,
        0,
        None,
        [
            group_remove(1, &[103]),
            full_store(Some(104), &[(105, 5)], NS_PLAIN),
        ],
    );
    let b4 = make_batch(
        4,
        0,
        None,
        [
            window_store(1, WINDOW_TOKENS, &[103, 105]),
            state_store(2, &[105]),
        ],
    );

    assert_eq!(rig.admit(0, &b1), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &b2), BatchOutcome::Applied);
    assert_eq!(rig.raw_overlaps(&p4), BTreeMap::from([(row, 4)]));
    assert_eq!(rig.capped_overlap(row, &p4), Cap { depth: 4, by: None });

    assert_eq!(
        rig.admit(0, &b4),
        BatchOutcome::Gap {
            expected: 3,
            received: 4
        }
    );
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 2,
            replay_pending: true,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(rig.indexed_blocks(0), 4);
    assert_eq!(rig.capped_overlap(row, &p5), Cap { depth: 4, by: None });

    assert_eq!(rig.admit(0, &b3), BatchOutcome::Applied);
    assert_eq!(rig.indexed_blocks(0), 5);
    assert_eq!(rig.raw_overlaps(&p5), BTreeMap::from([(row, 5)]));
    assert_eq!(
        rig.capped_overlap(row, &p5),
        Cap {
            depth: 2,
            by: Some(1)
        }
    );
    assert_eq!(
        rig.capped_overlap(row, &p4),
        Cap {
            depth: 2,
            by: Some(1)
        }
    );
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 3,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );

    assert_eq!(rig.admit(0, &b4), BatchOutcome::Applied);
    let view = rig.worker_view(row).expect("hybrid group view");
    assert!(view.is_complete());
    assert_eq!(
        (
            view.retained_blocks(),
            view.named_blocks(),
            view.pending_blocks()
        ),
        (5, 5, 0)
    );
    assert_eq!(rig.capped_overlap(row, &p5), Cap { depth: 5, by: None });

    // Replaying b3 carries a stale window eviction for 103, which b4 re-stored.
    assert_eq!(rig.admit(0, &b3), BatchOutcome::Skipped);
    assert_eq!(rig.capped_overlap(row, &p4), Cap { depth: 4, by: None });
    assert_eq!(rig.capped_overlap(row, &p5), Cap { depth: 5, by: None });

    let destructive_dup = make_batch(
        4,
        0,
        None,
        [
            group_remove(0, &[105]),
            group_remove(2, &[104]),
            full_store(Some(105), &[(106, 6)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[106]),
        ],
    );
    assert_eq!(rig.admit(0, &destructive_dup), BatchOutcome::Skipped);
    assert_eq!(rig.indexed_blocks(0), 5);
    assert_eq!(rig.raw_overlaps(&p6), BTreeMap::from([(row, 5)]));
    assert_eq!(rig.raw_overlaps(&phantom), BTreeMap::new());
    assert_eq!(rig.capped_overlap(row, &p4), Cap { depth: 4, by: None });
    assert_eq!(rig.capped_overlap(row, &p5), Cap { depth: 5, by: None });
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!((view.retained_blocks(), view.named_blocks()), (5, 5));
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 4,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
}

#[test]
fn hybrid_group_views_clear_completely_across_publisher_restarts() {
    let rig = Rig::single();
    let row = rig.ranks[0];
    let old_h = prompt_hashes(&[10, 11, 12, 13], NS_PLAIN);
    let mid_h = prompt_hashes(&[20, 21, 22], NS_PLAIN);
    let mid5_h = prompt_hashes(&[20, 21, 22, 23, 24], NS_PLAIN);
    let fresh_h = prompt_hashes(&[30, 31, 32], NS_PLAIN);

    let init1 = make_batch(
        1,
        0,
        None,
        [
            full_store(None, &[(201, 10), (202, 11)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[201, 202]),
            state_store(2, &[201, 202]),
        ],
    );
    let init2 = make_batch(
        2,
        0,
        None,
        [
            full_store(Some(202), &[(203, 12), (204, 13)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[203, 204]),
            state_store(2, &[203, 204]),
        ],
    );
    assert_eq!(rig.admit(0, &init1), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &init2), BatchOutcome::Applied);
    assert_eq!(rig.capped_overlap(row, &old_h), Cap { depth: 4, by: None });

    let restart_zero = make_batch(
        0,
        0,
        None,
        [
            full_store(None, &[(301, 20), (302, 21), (303, 22)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[301, 302]),
            state_store(2, &[301, 302, 303]),
        ],
    );
    assert_eq!(rig.admit(0, &restart_zero), BatchOutcome::Applied);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 0,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(rig.raw_overlaps(&old_h), BTreeMap::new());
    let view = rig.worker_view(row).expect("hybrid group view");
    assert_eq!(view.cap(&chain_prefixes(&old_h), 4, BLOCK_SIZE).depth, 0);
    assert_eq!(rig.raw_overlaps(&mid_h), BTreeMap::from([(row, 3)]));
    assert_eq!(
        rig.capped_overlap(row, &mid_h),
        Cap {
            depth: 2,
            by: Some(1)
        }
    );
    assert_eq!(
        (
            rig.indexed_blocks(0),
            view.retained_blocks(),
            view.named_blocks(),
            view.pending_blocks()
        ),
        (3, 3, 3, 0)
    );

    let fill_window = make_batch(1, 0, None, [window_store(1, WINDOW_TOKENS, &[303])]);
    let ext1 = make_batch(
        2,
        0,
        None,
        [
            full_store(Some(303), &[(304, 23)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[304]),
            state_store(2, &[304]),
        ],
    );
    let ext2 = make_batch(
        3,
        0,
        None,
        [
            full_store(Some(304), &[(305, 24)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[305]),
            state_store(2, &[305]),
        ],
    );
    assert_eq!(rig.admit(0, &fill_window), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &ext1), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &ext2), BatchOutcome::Applied);
    assert_eq!(rig.capped_overlap(row, &mid5_h), Cap { depth: 5, by: None });

    let restart_reconnect = make_batch(
        2,
        0,
        None,
        [
            full_store(None, &[(401, 30), (402, 31), (403, 32)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[401, 402, 403]),
            state_store(2, &[401, 402]),
        ],
    );
    assert_eq!(rig.admit(0, &restart_reconnect), BatchOutcome::Skipped);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 1);

    rig.sink.reconnected(rig.stream);
    assert_eq!(rig.admit(0, &restart_reconnect), BatchOutcome::Applied);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 2);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 2,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(rig.raw_overlaps(&mid5_h), BTreeMap::new());
    assert_eq!(view.cap(&chain_prefixes(&mid5_h), 5, BLOCK_SIZE).depth, 0);
    assert_eq!(rig.raw_overlaps(&fresh_h), BTreeMap::from([(row, 3)]));
    assert_eq!(
        rig.capped_overlap(row, &fresh_h),
        Cap {
            depth: 2,
            by: Some(2)
        }
    );
    assert!(view.is_complete());
    assert_eq!(
        (
            rig.indexed_blocks(0),
            view.retained_blocks(),
            view.named_blocks(),
            view.pending_blocks()
        ),
        (3, 3, 3, 0)
    );
}

#[test]
fn hybrid_group_views_recover_after_abandoned_snapshot_and_two_chunk_replacement() {
    let rig = Rig::single();
    let row = rig.ranks[0];
    let pre_h = prompt_hashes(&[40, 41], NS_PLAIN);
    let partial_h = prompt_hashes(&[50, 51], NS_PLAIN);
    let repl_h = prompt_hashes(&[60, 61, 62, 63], NS_PLAIN);

    let live = make_batch(
        1,
        0,
        None,
        [
            full_store(None, &[(501, 40), (502, 41)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[501, 502]),
            state_store(2, &[501, 502]),
        ],
    );
    assert_eq!(rig.admit(0, &live), BatchOutcome::Applied);
    assert_eq!(rig.capped_overlap(row, &pre_h), Cap { depth: 2, by: None });
    let view = rig.worker_view(row).expect("hybrid group view");

    rig.sink.resync(rig.stream, None, ResyncReason::Snapshot);
    assert_eq!(
        (
            rig.indexed_blocks(0),
            rig.group_retained_total(),
            view.retained_blocks(),
            view.named_blocks()
        ),
        (0, 0, 0, 0)
    );

    let abandoned_chunk0 = make_batch(
        40,
        0,
        Some(snapshot_meta(0, 2, 12)),
        [
            cleared(),
            full_store(None, &[(601, 50), (602, 51)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[601, 602]),
            state_store(2, &[601, 602]),
        ],
    );
    assert_eq!(rig.admit(0, &abandoned_chunk0), BatchOutcome::Applied);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 40,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(
        rig.capped_overlap(row, &partial_h),
        Cap { depth: 2, by: None }
    );

    // SnapshotAbandoned resets the cursor while keeping partial blocks until the next snapshot.
    rig.sink
        .resync(rig.stream, Some(0), ResyncReason::SnapshotAbandoned);
    assert_eq!(rig.tables.resyncs(ResyncReason::SnapshotAbandoned), 1);
    assert_eq!(rig.cursor(0), Some(KvCursor::default()));
    assert_eq!(rig.indexed_blocks(0), 2);
    assert_eq!(view.retained_blocks(), 2);

    rig.sink.resync(rig.stream, None, ResyncReason::Snapshot);
    assert_eq!(
        (
            rig.indexed_blocks(0),
            rig.group_retained_total(),
            view.retained_blocks(),
            view.named_blocks(),
            view.pending_blocks()
        ),
        (0, 0, 0, 0, 0)
    );
    assert_eq!(
        view.cap(&chain_prefixes(&partial_h), 2, BLOCK_SIZE).depth,
        0
    );

    let repl_chunk0 = make_batch(
        70,
        0,
        Some(snapshot_meta(0, 2, 11)),
        [
            cleared(),
            full_store(None, &[(701, 60), (702, 61)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[701, 702]),
            state_store(2, &[701, 702]),
        ],
    );
    let repl_chunk1 = make_batch(
        71,
        0,
        Some(snapshot_meta(1, 2, 11)),
        [
            full_store(Some(702), &[(703, 62), (704, 63)], NS_PLAIN),
            window_store(1, WINDOW_TOKENS, &[703]),
            state_store(2, &[703, 704]),
        ],
    );
    assert_eq!(rig.admit(0, &repl_chunk0), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &repl_chunk1), BatchOutcome::Applied);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 71,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(rig.tables.resyncs(ResyncReason::Snapshot), 2);
    assert_eq!(rig.raw_overlaps(&pre_h), BTreeMap::new());
    assert_eq!(rig.raw_overlaps(&partial_h), BTreeMap::new());
    assert_eq!(
        view.cap(&chain_prefixes(&partial_h), 2, BLOCK_SIZE).depth,
        0
    );
    assert_eq!(rig.raw_overlaps(&repl_h), BTreeMap::from([(row, 4)]));
    assert_eq!(
        rig.capped_overlap(row, &repl_h),
        Cap {
            depth: 3,
            by: Some(1)
        }
    );
    assert!(view.is_complete());
    assert_eq!(
        (
            rig.indexed_blocks(0),
            view.retained_blocks(),
            view.named_blocks(),
            view.pending_blocks()
        ),
        (4, 4, 4, 0)
    );

    let live_after = make_batch(72, 0, None, [window_store(1, WINDOW_TOKENS, &[704])]);
    assert_eq!(rig.admit(0, &live_after), BatchOutcome::Applied);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 72,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(rig.capped_overlap(row, &repl_h), Cap { depth: 4, by: None });
}

#[test]
fn hybrid_group_views_respect_lora_and_salted_namespace_isolation_across_restart() {
    let rig = Rig::single();
    let row = rig.ranks[0];
    let pre_blocks = [70, 71, 72, 73];
    let post_blocks = [80, 81, 82];
    let pre_a = prompt_hashes(&pre_blocks, NS_A);
    let pre_b = prompt_hashes(&pre_blocks, NS_B);
    let pre_plain = prompt_hashes(&pre_blocks, NS_PLAIN);
    let post_a = prompt_hashes(&post_blocks, NS_A);
    let post_b = prompt_hashes(&post_blocks, NS_B);
    let post_plain = prompt_hashes(&post_blocks, NS_PLAIN);

    let b1 = make_batch(
        1,
        0,
        None,
        [
            full_store(None, &[(801, 70), (802, 71), (803, 72), (804, 73)], NS_A),
            window_store(1, WINDOW_TOKENS, &[801, 802, 803]),
            state_store(2, &[801, 802, 803, 804]),
        ],
    );
    assert_eq!(rig.admit(0, &b1), BatchOutcome::Applied);
    let view = rig.worker_view(row).expect("hybrid group view");
    assert!(view.is_complete());
    assert_eq!(rig.raw_overlaps(&pre_a), BTreeMap::from([(row, 4)]));
    assert_eq!(
        rig.capped_overlap(row, &pre_a),
        Cap {
            depth: 3,
            by: Some(1)
        }
    );
    assert_eq!(rig.raw_overlaps(&pre_b), BTreeMap::new());
    assert_eq!(rig.capped_overlap(row, &pre_b), Cap { depth: 0, by: None });
    assert_eq!(view.cap(&chain_prefixes(&pre_b), 4, BLOCK_SIZE).depth, 0);
    assert_eq!(rig.raw_overlaps(&pre_plain), BTreeMap::new());
    assert_eq!(
        view.cap(&chain_prefixes(&pre_plain), 4, BLOCK_SIZE).depth,
        0
    );

    let b2 = make_batch(2, 0, None, [window_store(1, WINDOW_TOKENS, &[804])]);
    assert_eq!(rig.admit(0, &b2), BatchOutcome::Applied);
    assert_eq!(rig.capped_overlap(row, &pre_a), Cap { depth: 4, by: None });
    assert_eq!(view.cap(&chain_prefixes(&pre_b), 4, BLOCK_SIZE).depth, 0);

    let restart = make_batch(
        0,
        0,
        None,
        [
            full_store(None, &[(901, 80), (902, 81), (903, 82)], NS_A),
            window_store(1, WINDOW_TOKENS, &[901, 902, 903]),
            state_store(2, &[901, 902]),
        ],
    );
    assert_eq!(rig.admit(0, &restart), BatchOutcome::Applied);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(rig.raw_overlaps(&pre_a), BTreeMap::new());
    assert_eq!(view.cap(&chain_prefixes(&pre_a), 4, BLOCK_SIZE).depth, 0);
    assert_eq!(rig.raw_overlaps(&post_a), BTreeMap::from([(row, 3)]));
    assert_eq!(
        rig.capped_overlap(row, &post_a),
        Cap {
            depth: 2,
            by: Some(2)
        }
    );
    assert_eq!(rig.raw_overlaps(&post_b), BTreeMap::new());
    assert_eq!(rig.capped_overlap(row, &post_b), Cap { depth: 0, by: None });
    assert_eq!(view.cap(&chain_prefixes(&post_b), 3, BLOCK_SIZE).depth, 0);
    assert_eq!(rig.raw_overlaps(&post_plain), BTreeMap::new());
    assert_eq!(
        view.cap(&chain_prefixes(&post_plain), 3, BLOCK_SIZE).depth,
        0
    );
    assert_eq!(
        (
            rig.indexed_blocks(0),
            view.retained_blocks(),
            view.named_blocks(),
            view.pending_blocks()
        ),
        (3, 3, 3, 0)
    );
}

#[test]
fn lora_and_cache_salt_namespaces_stay_isolated_across_gap_replay_duplicates_and_restart() {
    let rig = Rig::single();
    let row = rig.ranks[0];
    let prompt = [100, 101, 102, 103];
    let h_a = prompt_hashes(&prompt, NS_A);
    let h_b = prompt_hashes(&prompt, NS_B);
    let h_c = prompt_hashes(&prompt, NS_C);
    let h_plain = prompt_hashes(&prompt, NS_PLAIN);

    let b1 = make_batch(
        1,
        0,
        None,
        [
            full_store(None, &[(1001, 100), (1002, 101)], NS_A),
            full_store(None, &[(2001, 100), (2002, 101), (2003, 102)], NS_B),
        ],
    );
    let b2 = make_batch(
        2,
        0,
        None,
        [
            group_remove(0, &[1002]),
            full_store(None, &[(3001, 100), (3002, 101)], NS_C),
        ],
    );
    let b3 = make_batch(
        3,
        0,
        None,
        [
            full_store(Some(1001), &[(1002, 101), (1003, 102)], NS_A),
            full_store(Some(3002), &[(3003, 102)], NS_C),
        ],
    );

    assert_eq!(rig.admit(0, &b1), BatchOutcome::Applied);
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(row, 2)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::new());
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::new());

    assert_eq!(
        rig.admit(0, &b3),
        BatchOutcome::Gap {
            expected: 2,
            received: 3
        }
    );
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(row, 2)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::new());

    assert_eq!(rig.admit(0, &b2), BatchOutcome::Applied);
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(row, 1)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(row, 2)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::new());

    assert_eq!(rig.admit(0, &b3), BatchOutcome::Applied);
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::new());
    assert_eq!(rig.indexed_blocks(0), 9);

    // Replaying b2 carries the stale eviction of 1002, which b3 re-stored.
    assert_eq!(rig.admit(0, &b2), BatchOutcome::Skipped);
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::new());

    let dup3 = make_batch(
        3,
        0,
        None,
        [
            group_remove(0, &[2001]),
            full_store(None, &[(4001, 100)], NS_PLAIN),
        ],
    );
    assert_eq!(rig.admit(0, &dup3), BatchOutcome::Skipped);
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(row, 3)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::new());
    assert_eq!(rig.indexed_blocks(0), 9);

    let restart = make_batch(
        0,
        0,
        None,
        [
            full_store(None, &[(3101, 100)], NS_C),
            full_store(None, &[(4101, 100), (4102, 101)], NS_PLAIN),
        ],
    );
    assert_eq!(rig.admit(0, &restart), BatchOutcome::Applied);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 0,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::new());
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::new());
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(row, 1)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::from([(row, 2)]));
    assert_eq!(rig.indexed_blocks(0), 3);
}

#[test]
fn single_dp_rank_restart_preserves_sibling_ranks_lora_and_salted_namespaces() {
    let rig = Rig::ranked(2);
    let (r0, r1) = (rig.ranks[0], rig.ranks[1]);
    let prompt = [200, 201, 202, 203];
    let h_a = prompt_hashes(&prompt, NS_A);
    let h_b = prompt_hashes(&prompt, NS_B);
    let h_c = prompt_hashes(&prompt, NS_C);
    let h_plain = prompt_hashes(&prompt, NS_PLAIN);

    let r0_b1 = make_batch(
        1,
        0,
        None,
        [full_store(
            None,
            &[(5001, 200), (5002, 201), (5003, 202)],
            NS_A,
        )],
    );
    let r0_b2 = make_batch(
        2,
        0,
        None,
        [full_store(None, &[(5101, 200), (5102, 201)], NS_B)],
    );
    let r1_b1 = make_batch(
        1,
        1,
        None,
        [full_store(None, &[(6001, 200), (6002, 201)], NS_A)],
    );
    let r1_b2 = make_batch(
        2,
        1,
        None,
        [full_store(
            None,
            &[(6101, 200), (6102, 201), (6103, 202), (6104, 203)],
            NS_C,
        )],
    );
    assert_eq!(rig.admit(0, &r0_b1), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &r0_b2), BatchOutcome::Applied);
    assert_eq!(rig.admit(1, &r1_b1), BatchOutcome::Applied);
    assert_eq!(rig.admit(1, &r1_b2), BatchOutcome::Applied);
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(r0, 3), (r1, 2)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(r0, 2)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(r1, 4)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::new());

    let r0_b3 = make_batch(3, 0, None, [group_remove(0, &[5102])]);
    let r0_b4 = make_batch(
        4,
        0,
        None,
        [full_store(Some(5101), &[(5102, 201), (5103, 202)], NS_B)],
    );
    let r1_b3 = make_batch(3, 1, None, [full_store(Some(6002), &[(6003, 202)], NS_A)]);
    assert_eq!(
        rig.admit(0, &r0_b4),
        BatchOutcome::Gap {
            expected: 3,
            received: 4
        }
    );
    assert_eq!(rig.admit(1, &r1_b3), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &r0_b3), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &r0_b4), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &r0_b3), BatchOutcome::Skipped);
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(r0, 3), (r1, 3)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(r0, 3)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(r1, 4)]));

    let r0_restart_zero = make_batch(0, 0, None, [full_store(None, &[(5201, 200)], NS_B)]);
    assert_eq!(rig.admit(0, &r0_restart_zero), BatchOutcome::Applied);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 0,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(
        rig.cursor(1),
        Some(KvCursor {
            applied: 3,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!((rig.indexed_blocks(0), rig.indexed_blocks(1)), (1, 7));
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(r1, 3)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::from([(r0, 1)]));
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(r1, 4)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::new());

    let r0_seq1 = make_batch(1, 0, None, [full_store(Some(5201), &[(5202, 201)], NS_B)]);
    let r0_seq2 = make_batch(2, 0, None, [full_store(Some(5202), &[(5203, 202)], NS_B)]);
    let r0_seq3 = make_batch(3, 0, None, [full_store(Some(5203), &[(5204, 203)], NS_B)]);
    assert_eq!(rig.admit(0, &r0_seq1), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &r0_seq2), BatchOutcome::Applied);
    assert_eq!(rig.admit(0, &r0_seq3), BatchOutcome::Applied);

    let r0_reconnect_restart = make_batch(2, 0, None, [full_store(None, &[(5301, 200)], NS_PLAIN)]);
    assert_eq!(rig.admit(0, &r0_reconnect_restart), BatchOutcome::Skipped);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 1);

    rig.sink.reconnected(rig.stream);
    let r1_seq4 = make_batch(4, 1, None, [full_store(Some(6003), &[(6004, 203)], NS_A)]);
    assert_eq!(rig.admit(1, &r1_seq4), BatchOutcome::Applied);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 1);

    assert_eq!(rig.admit(0, &r0_reconnect_restart), BatchOutcome::Applied);
    assert_eq!(rig.tables.resyncs(ResyncReason::PublisherRestart), 2);
    assert_eq!(
        rig.cursor(0),
        Some(KvCursor {
            applied: 2,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!((rig.indexed_blocks(0), rig.indexed_blocks(1)), (1, 8));
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(r1, 4)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::new());
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(r1, 4)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::from([(r0, 1)]));
}

#[test]
fn sglang_recurrent_state_worker_caps_groupless_overlaps_across_dp_ranks() {
    let store = Arc::new(MemoryStore::new());
    let tables = Arc::new(KvTables::default());
    let objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::<Members>::new()))
            .with_kv_tables(Arc::clone(&tables)),
    );
    let mut labels = BTreeMap::new();
    labels.insert("uses_mamba_radix_cache".to_owned(), "true".to_owned());
    labels.insert("mamba_path_state_cap".to_owned(), "1".to_owned());

    let mut ranks = Vec::new();
    for rank in 0..2u16 {
        let key = if rank == 0 {
            ENGINE_URL.to_owned()
        } else {
            format!("{ENGINE_URL}#{rank}")
        };
        let mut facts = rank_facts(key, rank, 2);
        facts.labels = labels.clone();
        ranks.push(
            objects
                .upsert(&store, facts, Registrant::Control)
                .expect("hybrid row upsert")
                .id(),
        );
    }
    let plain_url = "http://plain:8000";
    let mut plain_facts = rank_facts(plain_url.to_owned(), 0, 1);
    plain_facts.engine = plain_url.to_owned();
    let plain_row = objects
        .upsert(&store, plain_facts, Registrant::Control)
        .expect("plain row upsert")
        .id();

    let host = KvHost::new(Arc::clone(&objects));
    let w_hybrid = objects.registry().get_by_url(ENGINE_URL).expect("hybrid");
    let (sink_h, stream_h) = host
        .open(host.enroll(&w_hybrid, MODEL), &w_hybrid, MODEL)
        .expect("hybrid feed");
    let w_plain = objects.registry().get_by_url(plain_url).expect("plain");
    let (sink_p, stream_p) = host
        .open(host.enroll(&w_plain, MODEL), &w_plain, MODEL)
        .expect("plain feed");

    let groupless = |parent: Option<i64>, pairs: &[(i64, u32)]| {
        Data::Stored(KvBlocksStored {
            blocks: pairs
                .iter()
                .map(|&(hash, block_id)| KvBlock {
                    block_hash: hash,
                    token_ids: tokens_for(block_id).to_vec(),
                    block_size: BLOCK_SIZE as i32,
                    ..KvBlock::default()
                })
                .collect(),
            parent_block_hash: parent,
            ..KvBlocksStored::default()
        })
    };

    let b_r0 = make_batch(
        1,
        0,
        None,
        [groupless(None, &[(10, 1), (11, 2), (12, 3), (13, 4)])],
    );
    let b_r1 = make_batch(
        1,
        1,
        None,
        [groupless(None, &[(20, 1), (21, 2), (22, 3), (23, 4)])],
    );
    let b_plain = make_batch(
        1,
        0,
        None,
        [groupless(None, &[(30, 1), (31, 2), (32, 3), (33, 4)])],
    );
    assert_eq!(
        sink_h.admit(stream_h, 0, batch_facts(&b_r0), &b_r0),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink_h.admit(stream_h, 1, batch_facts(&b_r1), &b_r1),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink_p.admit(stream_p, 0, batch_facts(&b_plain), &b_plain),
        BatchOutcome::Applied
    );

    let rig = Rig {
        tables: Arc::clone(&tables),
        sink: Arc::clone(&sink_h),
        stream: stream_h,
        ranks: vec![ranks[0], ranks[1], plain_row],
    };
    let interior = prompt_hashes(&[1, 2], NS_PLAIN);
    let full = prompt_hashes(&[1, 2, 3, 4], NS_PLAIN);

    assert!(
        rig.worker_view(plain_row).is_none(),
        "plain worker gets no view"
    );
    assert_eq!(rig.capped_overlap(ranks[0], &interior).depth, 0);
    assert_eq!(rig.capped_overlap(ranks[1], &interior).depth, 0);
    assert_eq!(rig.capped_overlap(ranks[0], &full).depth, 4);
    assert_eq!(rig.capped_overlap(ranks[1], &full).depth, 4);
    assert_eq!(rig.raw_overlaps(&interior).get(&plain_row), Some(&2));

    // Branch off block 11 on rank 0 -> rank 0 becomes usable at depth 2 while rank 1 stays 0.
    let branch = make_batch(2, 0, None, [groupless(Some(11), &[(14, 99)])]);
    assert_eq!(
        sink_h.admit(stream_h, 0, batch_facts(&branch), &branch),
        BatchOutcome::Applied
    );
    assert_eq!(rig.capped_overlap(ranks[0], &interior).depth, 2);
    assert_eq!(rig.capped_overlap(ranks[1], &interior).depth, 0);

    #[cfg(feature = "controller")]
    {
        let lent = tables.lend(MODEL).expect("model index lent");
        let (chain, groups) = lent.chain();
        let (n0, n1) = (
            lent.number_of(ranks[0]).expect("rank 0 number"),
            lent.number_of(ranks[1]).expect("rank 1 number"),
        );
        let mut kept = Vec::new();
        let mask = [(1u64 << n0) | (1u64 << n1)];
        deepest_within_groups(
            chain,
            groups,
            &interior,
            BLOCK_SIZE as u32,
            &mask,
            1,
            &mut |_| 0,
            &mut kept,
        );
        assert_eq!(kept, vec![(n0, 2)]);
    }
}

#[test]
fn dp_ranks_resolve_and_refresh_inferred_state_per_row() {
    use crate::store::WorkerPatch;

    let store = Arc::new(MemoryStore::new());
    let tables = Arc::new(KvTables::default());
    let objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::<Members>::new()))
            .with_kv_tables(Arc::clone(&tables)),
    );

    let mut labels0 = BTreeMap::new();
    labels0.insert("uses_mamba_radix_cache".to_owned(), "true".to_owned());
    labels0.insert("mamba_path_state_cap".to_owned(), "2".to_owned());
    let mut facts0 = rank_facts(ENGINE_URL.to_owned(), 0, 2);
    facts0.labels = labels0.clone();
    let r0 = objects
        .upsert(&store, facts0, Registrant::Control)
        .expect("rank 0 upsert")
        .id();

    let mut labels1 = BTreeMap::new();
    labels1.insert("uses_mamba_radix_cache".to_owned(), "true".to_owned());
    labels1.insert("mamba_path_state_cap".to_owned(), "1".to_owned());
    let mut facts1 = rank_facts(format!("{ENGINE_URL}#1"), 1, 2);
    facts1.labels = labels1.clone();
    let r1 = objects
        .upsert(&store, facts1, Registrant::Control)
        .expect("rank 1 upsert")
        .id();

    let host = KvHost::new(Arc::clone(&objects));
    let w0 = objects.registry().get_by_url(ENGINE_URL).expect("rank 0");
    let (sink, stream) = host
        .open(host.enroll(&w0, MODEL), &w0, MODEL)
        .expect("carrier feed");

    let groupless = |pairs: &[(i64, u32)]| {
        Data::Stored(KvBlocksStored {
            blocks: pairs
                .iter()
                .map(|&(hash, block_id)| KvBlock {
                    block_hash: hash,
                    token_ids: tokens_for(block_id).to_vec(),
                    block_size: BLOCK_SIZE as i32,
                    ..KvBlock::default()
                })
                .collect(),
            ..KvBlocksStored::default()
        })
    };

    let b0 = make_batch(1, 0, None, [groupless(&[(10, 1), (11, 2), (12, 3)])]);
    let b1 = make_batch(1, 1, None, [groupless(&[(20, 1), (21, 2), (22, 3)])]);
    assert_eq!(
        sink.admit(stream, 0, batch_facts(&b0), &b0),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink.admit(stream, 1, batch_facts(&b1), &b1),
        BatchOutcome::Applied
    );

    let rig = Rig {
        tables: Arc::clone(&tables),
        sink: Arc::clone(&sink),
        stream,
        ranks: vec![r0, r1],
    };
    let interior = prompt_hashes(&[1, 2], NS_PLAIN);
    let full = prompt_hashes(&[1, 2, 3], NS_PLAIN);

    // Rank 0 has cap 2 (uncapped), rank 1 has cap 1 (capped interior hits).
    assert!(rig.worker_view(r0).is_none());
    assert_eq!(rig.raw_overlaps(&interior).get(&r0), Some(&2));
    assert_eq!(rig.capped_overlap(r1, &interior).depth, 0);
    assert_eq!(rig.capped_overlap(r1, &full).depth, 3);

    // Patch rank 1 to cap 2 -> immediately lifts cap on rank 1 while retaining blocks.
    let sig = objects.subscribe_event_signals();
    assert!(objects
        .patch(
            &store,
            r1,
            WorkerPatch {
                labels: Some(labels0.clone()),
                ..Default::default()
            },
            1,
        )
        .is_some());
    assert!(rig.worker_view(r1).is_none());
    assert_eq!(rig.raw_overlaps(&interior).get(&r1), Some(&2));
    assert!(!sig.has_changed().expect("watch open"));

    // Patch rank 0 to cap 1 -> drops only rank 0's stale uncapped blocks without resetting the
    // shared carrier stream, preserves rank 1, and caps new stores on rank 0.
    assert!(objects
        .patch(
            &store,
            r0,
            WorkerPatch {
                labels: Some(labels1.clone()),
                ..Default::default()
            },
            1,
        )
        .is_some());
    assert!(!sig.has_changed().expect("watch open"));
    assert!(objects.take_signals_reset().is_empty());
    assert_eq!(rig.raw_overlaps(&interior).get(&r0), None);
    assert_eq!(rig.raw_overlaps(&interior).get(&r1), Some(&2));
    let b0_next = make_batch(2, 0, None, [groupless(&[(30, 1), (31, 2), (32, 3)])]);
    assert_eq!(
        sink.admit(stream, 0, batch_facts(&b0_next), &b0_next),
        BatchOutcome::Applied
    );
    assert_eq!(rig.capped_overlap(r0, &interior).depth, 0);
    assert_eq!(rig.capped_overlap(r0, &full).depth, 3);

    // Patch rank 1 back to cap 1 while populated -> clears only rank 1, preserves rank 0, and
    // leaves the carrier stream uninterrupted.
    assert!(objects
        .patch(
            &store,
            r1,
            WorkerPatch {
                labels: Some(labels1),
                ..Default::default()
            },
            2,
        )
        .is_some());
    assert!(!sig.has_changed().expect("watch open"));
    assert!(objects.take_signals_reset().is_empty());
    assert_eq!(rig.raw_overlaps(&interior).get(&r1), None);
    assert_eq!(rig.capped_overlap(r0, &full).depth, 3);
}

#[cfg(feature = "controller")]
#[test]
fn disabling_last_inferred_lane_retires_view_and_restores_empty_group_views() {
    use crate::store::WorkerPatch;

    let store = Arc::new(MemoryStore::new());
    let tables = Arc::new(KvTables::default());
    let objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::<Members>::new()))
            .with_kv_tables(Arc::clone(&tables)),
    );

    let mut cap1 = BTreeMap::new();
    cap1.insert("uses_mamba_radix_cache".to_owned(), "true".to_owned());
    cap1.insert("mamba_path_state_cap".to_owned(), "1".to_owned());
    let mut cap2 = BTreeMap::new();
    cap2.insert("uses_mamba_radix_cache".to_owned(), "true".to_owned());
    cap2.insert("mamba_path_state_cap".to_owned(), "2".to_owned());

    let mut facts = rank_facts(ENGINE_URL.to_owned(), 0, 1);
    facts.labels = cap1.clone();
    let r0 = objects
        .upsert(&store, facts, Registrant::Control)
        .expect("row upsert")
        .id();

    let host = KvHost::new(Arc::clone(&objects));
    let w0 = objects.registry().get_by_url(ENGINE_URL).expect("worker");
    let (sink, stream) = host
        .open(host.enroll(&w0, MODEL), &w0, MODEL)
        .expect("feed");
    let groupless = |pairs: &[(i64, u32)]| {
        Data::Stored(KvBlocksStored {
            blocks: pairs
                .iter()
                .map(|&(hash, block_id)| KvBlock {
                    block_hash: hash,
                    token_ids: tokens_for(block_id).to_vec(),
                    block_size: BLOCK_SIZE as i32,
                    ..KvBlock::default()
                })
                .collect(),
            ..KvBlocksStored::default()
        })
    };

    let b1 = make_batch(1, 0, None, [groupless(&[(10, 1), (11, 2), (12, 3)])]);
    assert_eq!(
        sink.admit(stream, 0, batch_facts(&b1), &b1),
        BatchOutcome::Applied
    );

    let lent = tables.lend(MODEL).expect("model index lent");
    assert!(!lent.chain().1.is_empty());

    assert!(objects
        .patch(
            &store,
            r0,
            WorkerPatch {
                labels: Some(cap2),
                ..Default::default()
            },
            1,
        )
        .is_some());
    assert!(
        lent.chain().1.is_empty(),
        "disabling the last inferred-only lane must retire its GroupViews entry"
    );

    // Subsequent batches drop the cached worker view handle and keep GroupViews empty.
    let b2 = make_batch(2, 0, None, [groupless(&[(20, 4), (21, 5), (22, 6)])]);
    assert_eq!(
        sink.admit(stream, 0, batch_facts(&b2), &b2),
        BatchOutcome::Applied
    );
    assert!(lent.chain().1.is_empty());

    // Re-enabling inference attaches a fresh view and caps new stores again.
    assert!(objects
        .patch(
            &store,
            r0,
            WorkerPatch {
                labels: Some(cap1),
                ..Default::default()
            },
            2,
        )
        .is_some());
    let b3 = make_batch(3, 0, None, [groupless(&[(30, 7), (31, 8), (32, 9)])]);
    assert_eq!(
        sink.admit(stream, 0, batch_facts(&b3), &b3),
        BatchOutcome::Applied
    );
    assert!(!lent.chain().1.is_empty());
    let rig = Rig {
        tables: Arc::clone(&tables),
        sink: Arc::clone(&sink),
        stream,
        ranks: vec![r0],
    };
    let interior = prompt_hashes(&[7, 8], NS_PLAIN);
    let full = prompt_hashes(&[7, 8, 9], NS_PLAIN);
    assert_eq!(rig.capped_overlap(r0, &interior).depth, 0);
    assert_eq!(rig.capped_overlap(r0, &full).depth, 3);
}
