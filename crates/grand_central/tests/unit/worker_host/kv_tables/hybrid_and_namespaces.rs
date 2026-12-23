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
            use crate::{engine::overlap, worker_host::kv_tables::WORDS_PER_SHARD};

            let lent = self.tables.lend(MODEL).expect("model index should be lent");
            let (chain, groups) = lent.chain();
            let worker = lent
                .number_of(row)
                .expect("worker should have an index number");
            let word = (worker as usize) / 64;
            let mut within = vec![0u64; word + 1];
            within[word] = 1u64 << (worker % 64);
            let mut kept = Vec::new();
            overlap::deepest_sharded_within_groups(
                &chain.index,
                WORDS_PER_SHARD,
                groups,
                |s| chain.shard_gen(s),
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
        })
    );
    assert_eq!(
        rig.cursor(1),
        Some(KvCursor {
            applied: 3,
            replay_pending: false,
            degraded: false,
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
        })
    );
    assert_eq!((rig.indexed_blocks(0), rig.indexed_blocks(1)), (1, 8));
    assert_eq!(rig.raw_overlaps(&h_a), BTreeMap::from([(r1, 4)]));
    assert_eq!(rig.raw_overlaps(&h_b), BTreeMap::new());
    assert_eq!(rig.raw_overlaps(&h_c), BTreeMap::from([(r1, 4)]));
    assert_eq!(rig.raw_overlaps(&h_plain), BTreeMap::from([(r0, 1)]));
}

#[test]
fn pick_shard_follows_band_and_least_loaded_order() {
    use crate::worker_host::kv_tables::{pick_shard, INDEX_SHARDS, INDEX_WORKERS, WORDS_PER_SHARD};

    let live_with = |counts: [usize; INDEX_SHARDS]| {
        let mut live = [0u64; INDEX_WORKERS / 64];
        let mask = |n: usize| if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        for (s, c) in counts.into_iter().enumerate() {
            (live[s * WORDS_PER_SHARD], live[s * WORDS_PER_SHARD + 1]) =
                (mask(c.min(64)), mask(c.saturating_sub(64)));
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
        assert_eq!(pick_shard(&live_with(counts)), expected, "{counts:?}");
    }
}

#[cfg(feature = "controller")]
#[test]
fn dense_sharded_tracks_nonempty_and_shard_gens() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use kv_index::{ApplyError, ChainBlockMap, StoredBlock};

    use crate::worker_host::kv_tables::{to_sharded, DenseSharded};

    let blk = |h: u64| StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: ContentHash(h),
    };
    let sharded = DenseSharded::new_for_test();
    let (w0, mut map) = (
        sharded.intern_worker("w0").expect("w0"),
        ChainBlockMap::new(),
    );
    let st = || (sharded.is_empty(), sharded.shard_gen(0));
    let put_d = |w, hs: &[u64], m: &mut ChainBlockMap| {
        let blks: Vec<_> = hs.iter().map(|&h| blk(h)).collect();
        sharded.apply_stored(w, &blks, None, m).expect("store");
    };
    assert_eq!(st(), (true, (0, false)));
    sharded.apply_removed(w0, &[SequenceHash(9)], &mut map);
    sharded.apply_cleared(w0, &mut map);
    put_d(w0, &[], &mut map);
    assert_eq!(st(), (true, (0, false)));
    put_d(w0, &[1], &mut map);
    assert_eq!(st(), (false, (1, false)));
    put_d(w0, &[2], &mut map);
    sharded.apply_removed(w0, &[SequenceHash(999)], &mut map);
    assert_eq!(sharded.shard_gen(0), (2, false));
    sharded.apply_removed(w0, &[SequenceHash(2)], &mut map);
    assert_eq!(st(), (false, (3, false)));
    sharded.apply_removed(w0, &[SequenceHash(1)], &mut map);
    assert!(
        sharded.is_empty()
            && map.is_empty()
            && map.capacity() > 0
            && sharded.shard_gen(0) == (4, false)
    );
    sharded.apply_cleared(w0, &mut map);
    assert_eq!(
        (st(), map.capacity(), sharded.shard_gen(1)),
        ((true, (4, false)), 0, (0, false))
    );

    let refused = sharded.apply_stored(w0, &[blk(3)], Some(SequenceHash(7)), &mut map);
    assert!(matches!(refused, Err(ApplyError::WorkerNotTracked)) && st() == (true, (4, false)));
    let id0 = to_sharded(w0).expect("id0");
    sharded.bump_gen(id0, || {
        assert_eq!(st(), (true, (4, true)));
        sharded
            .index
            .apply_stored(id0, &[blk(6)], None, &mut map)
            .expect("store");
        assert!(!sharded.is_empty());
    });
    assert_eq!(st(), (false, (5, false)));
    sharded.apply_cleared(w0, &mut map);
    assert_eq!((st(), map.capacity()), ((true, (6, false)), 0));

    let w8 = (1..=8)
        .map(|at| sharded.intern_worker(&format!("w{at}")).expect("w"))
        .last()
        .expect("w8");
    assert!((128..256).contains(&w8));
    let mut map8 = ChainBlockMap::new();
    for h in [4, 5] {
        put_d(w8, &[h], &mut map8);
    }
    let ((g0, b0), (g1, b1), id8) = (
        sharded.shard_gen(0),
        sharded.shard_gen(1),
        to_sharded(w8).expect("id8"),
    );
    assert_eq!((b0, b1, g1), (false, false, 2));
    sharded.bump_gen(id8, || {
        assert_eq!(sharded.shard_gen(1), (g1, true));
        sharded.bump_gen(id8, || assert_eq!(sharded.shard_gen(1), (g1, true)));
        assert_eq!(sharded.shard_gen(1), (g1 + 1, true));
    });
    assert_eq!(sharded.shard_gen(1), (g1 + 2, false));
    assert!(catch_unwind(AssertUnwindSafe(|| sharded.bump_gen(id8, || panic!("op")))).is_err());
    assert_eq!(
        (sharded.shard_gen(1), sharded.shard_gen(0)),
        ((g1 + 3, false), (g0, false))
    );
}

#[cfg(feature = "controller")]
#[test]
fn deepest_sharded_heap_avoids_rescan_on_ascending_depths() {
    use kv_index::{ChainBlockMap, GroupKind, GroupViews, ShardedChainIndex, StoredBlock};

    use crate::engine::overlap;

    let hashes: Vec<u64> = (1..=1_024u64).collect();
    let blks: Vec<StoredBlock> = hashes
        .iter()
        .map(|&h| StoredBlock {
            seq_hash: SequenceHash(h),
            content_hash: ContentHash(h),
        })
        .collect();
    let (idx, groups, all) = (
        ShardedChainIndex::new(8, 128),
        GroupViews::new(),
        [u64::MAX; 16],
    );
    let mut maps = Vec::with_capacity(1_024);
    for s in 0..8usize {
        for l in 0..128usize {
            let dense = s * 128 + l;
            let id = idx
                .intern_worker_in(s, &format!("a-{dense}"))
                .expect("intern");
            let mut m = ChainBlockMap::new();
            idx.apply_stored(id, &blks[..=dense], None, &mut m)
                .expect("store");
            maps.push(m);
        }
    }
    let (mut asked, mut kept) = (Vec::new(), Vec::new());
    overlap::deepest_sharded_within_groups(
        &idx,
        2,
        &groups,
        |_| (0, false),
        &hashes,
        4,
        &all,
        64,
        &mut |n| {
            asked.push(n);
            0
        },
        &mut kept,
    );
    let stats = overlap::take_lookup_stats();
    kept.sort_unstable();
    let want: Vec<(u32, u32)> = (960..1_024u32).map(|w| (w, w + 1)).collect();
    assert_eq!((asked, kept), (vec![], want));
    assert!(
        stats.peak_buffer <= 64
            && stats.peak_heap <= 64
            && stats.candidate_visits == 1_024
            && stats.heap_steps > 0
            && stats.heap_steps < 10_000,
        "{stats:?}"
    );

    // State-capped ascending depths and cutoff ties across 8 shards.
    let (cap_idx, cap_groups) = (ShardedChainIndex::new(8, 128), GroupViews::new());
    let main_pairs: Vec<_> = hashes[..128]
        .iter()
        .map(|&h| (SequenceHash(h), ContentHash(h)))
        .collect();
    let mut cap_maps = Vec::with_capacity(128);
    for s in 0..8usize {
        for l in 0..16usize {
            let dense = (s * 128 + l) as u32;
            let id = cap_idx
                .intern_worker_in(s, &format!("c-{dense}"))
                .expect("intern");
            let mut m = ChainBlockMap::new();
            cap_idx
                .apply_stored(id, &blks[..128], None, &mut m)
                .expect("store");
            cap_maps.push(m);
            let rank = s * 16 + l;
            let cap_len = if rank < 100 {
                rank / 2 + 1
            } else if rank < 120 {
                55
            } else {
                60 + (rank - 120)
            };
            let view = cap_groups.get_or_create(dense);
            view.learn(1, Some(GroupKind::State), 4);
            view.main_stored(None, &main_pairs);
            let kept_seqs: Vec<_> = hashes[..cap_len].iter().map(|&h| SequenceHash(h)).collect();
            view.group_stored(1, &kept_seqs);
        }
    }
    let mask16 = [
        0xffffu64, 0, 0xffff, 0, 0xffff, 0, 0xffff, 0, 0xffff, 0, 0xffff, 0, 0xffff, 0, 0xffff, 0,
    ];
    let (mut asked, mut kept) = (Vec::new(), Vec::new());
    overlap::deepest_sharded_within_groups(
        &cap_idx,
        2,
        &cap_groups,
        |_| (0, false),
        &hashes[..128],
        4,
        &mask16,
        12,
        &mut |n| {
            asked.push(n);
            n - 1
        },
        &mut kept,
    );
    let stats = overlap::take_lookup_stats();
    assert_eq!(asked, vec![20, 19, 18, 17]);
    assert!(
        stats.peak_buffer <= 12
            && stats.peak_heap <= 12
            && stats.candidate_visits == 128
            && stats.heap_steps < 1_000,
        "{stats:?}"
    );
    kept.sort_unstable();
    let mut want_cap: Vec<(u32, u32)> = (0..8u32)
        .map(|i| {
            let rank = 120 + i as usize;
            ((rank / 16 * 128 + rank % 16) as u32, 60 + i)
        })
        .collect();
    for rank in 116..120usize {
        want_cap.push(((rank / 16 * 128 + rank % 16) as u32, 55));
    }
    want_cap.sort_unstable();
    assert_eq!(kept, want_cap);
}

#[cfg(feature = "controller")]
#[test]
fn deepest_sharded_retries_busy_active_writers_with_equal_generations() {
    use kv_index::{ChainBlockMap, GroupViews, ShardedChainIndex, StoredBlock};

    use crate::engine::overlap;

    let blk = |h: u64| StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: ContentHash(h),
    };
    let index = ShardedChainIndex::new(2, 128);
    let (w0, w1) = (
        index.intern_worker_in(0, "w0").expect("w0"),
        index.intern_worker_in(1, "w1").expect("w1"),
    );
    let (mut m0, mut m1) = (ChainBlockMap::new(), ChainBlockMap::new());
    let put = |w, h, parent: Option<u64>, m: &mut ChainBlockMap| {
        index
            .apply_stored(w, &[blk(h)], parent.map(SequenceHash), m)
            .expect("store");
    };
    let (groups, both) = (GroupViews::new(), [1u64, 0, 1u64, 0]);
    put(w0, 11, None, &mut m0);
    put(w1, 11, None, &mut m1);

    let ask = |gen_fn: &mut dyn FnMut(usize) -> (u64, bool), pick: &mut dyn FnMut(u32) -> u32| {
        let (mut asked, mut kept) = (Vec::new(), Vec::new());
        overlap::deepest_sharded_within_groups(
            &index,
            2,
            &groups,
            gen_fn,
            &[11, 22],
            4,
            &both,
            1,
            &mut |n| {
                asked.push(n);
                pick(n)
            },
            &mut kept,
        );
        (asked, kept)
    };

    // Equal generations while writers remain active across both shards must still retry.
    let mut calls = 0usize;
    let (_, kept) = ask(
        &mut |s| {
            calls += 1;
            if calls == 4 {
                put(w0, 22, Some(11), &mut m0);
            }
            if calls <= 4 {
                (0, true)
            } else {
                (u64::from(s == 0), false)
            }
        },
        &mut |_| 0,
    );
    assert_eq!((kept, calls), (vec![(0, 2)], 8));

    // Post-pass busy with an equal generation must retry until the writer finishes.
    index.apply_removed(w0, &[SequenceHash(22)], &mut m0);
    let mut pc = 0usize;
    let (_, kept) = ask(
        &mut |s| {
            pc += 1;
            if pc == 4 && s == 1 {
                put(w1, 22, Some(11), &mut m1);
            }
            match pc {
                1..=2 => (0, false),
                3..=4 => (0, s == 1),
                _ => (u64::from(s == 1), false),
            }
        },
        &mut |_| 0,
    );
    assert_eq!((kept, pc), (vec![(128, 2)], 8));

    // Persistent active writer exhausts at the 16-pass bound and draws RNG at most once.
    put(w0, 22, Some(11), &mut m0);
    let (mut ec, mut seq) = (0usize, [0u32, 1].into_iter());
    let (asked, kept) = ask(
        &mut |_| {
            ec += 1;
            (0, true)
        },
        &mut |n| {
            assert_eq!(n, 2);
            seq.next().expect("draw")
        },
    );
    assert_eq!((ec, asked.len(), kept), (2 + 2 * 15, 1, vec![(0, 2)]));
}

#[cfg(feature = "controller")]
#[test]
fn group_aware_tie_break_drops_read_guard_before_below() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::mpsc,
        time::Duration,
    };

    use kv_index::{ChainBlockMap, ChainIndex, GroupViews, ShardedChainIndex, StoredBlock};

    use crate::engine::overlap;

    fn run_with_scoped_remove(
        groups: &GroupViews,
        timeout: Duration,
        lookup: impl FnOnce(&mut dyn FnMut(u32) -> u32),
    ) {
        let _ = groups.get_or_create(9);
        std::thread::scope(|scope| {
            let (go_tx, go_rx) = mpsc::sync_channel::<()>(0);
            let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
            scope.spawn(move || {
                if go_rx.recv().is_ok() {
                    groups.remove(9);
                    let _ = done_tx.send(());
                }
            });
            let mut go_tx = Some(go_tx);
            lookup(&mut |_| {
                if let Some(tx) = go_tx.take() {
                    tx.send(()).expect("signal writer");
                    done_rx
                        .recv_timeout(timeout)
                        .expect("groups read guard must be dropped before below");
                }
                1
            });
        });
    }

    let blks = [11u64, 22].map(|h| StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: ContentHash(h),
    });
    let (plain, sharded, groups) = (
        ChainIndex::with_max_workers(16),
        ShardedChainIndex::new(2, 128),
        GroupViews::new(),
    );
    for (i, name) in ["w0", "w1"].into_iter().enumerate() {
        let wp = plain.intern_worker(name).expect(name);
        plain
            .apply_stored(wp, &blks, None, &mut ChainBlockMap::new())
            .expect("plain");
        let ws = sharded.intern_worker_in(i, name).expect(name);
        sharded
            .apply_stored(ws, &blks, None, &mut ChainBlockMap::new())
            .expect("sharded");
    }

    let timeout = Duration::from_secs(5);
    let (mut asked, mut kept) = (Vec::new(), Vec::new());
    run_with_scoped_remove(&groups, timeout, |below| {
        overlap::deepest_within_groups(
            &plain,
            &groups,
            &[11, 22],
            4,
            &[0b11],
            1,
            &mut |n| {
                asked.push(n);
                below(n)
            },
            &mut kept,
        );
    });
    assert_eq!(
        (asked, kept, groups.is_empty()),
        (vec![2], vec![(1, 2)], true)
    );

    let (mut s_asked, mut s_kept) = (Vec::new(), Vec::new());
    run_with_scoped_remove(&groups, timeout, |below| {
        overlap::deepest_sharded_within_groups(
            &sharded,
            2,
            &groups,
            |_| (0, false),
            &[11, 22],
            4,
            &[1, 0, 1, 0],
            1,
            &mut |n| {
                s_asked.push(n);
                below(n)
            },
            &mut s_kept,
        );
    });
    assert_eq!(
        (s_asked, s_kept, groups.is_empty()),
        (vec![2], vec![(128, 2)], true)
    );

    #[cfg(feature = "test-util")]
    {
        let (mut o_asked, mut o_kept) = (Vec::new(), Vec::new());
        run_with_scoped_remove(&groups, timeout, |below| {
            overlap::deepest_of_within_groups(
                [(0, 2), (1, 2)],
                &groups,
                &[11, 22],
                4,
                &[0b11],
                1,
                &mut |n| {
                    o_asked.push(n);
                    below(n)
                },
                &mut o_kept,
            );
        });
        let stats = overlap::take_lookup_stats();
        assert_eq!(
            (o_asked, o_kept, groups.is_empty()),
            (vec![2], vec![(1, 2)], true)
        );
        assert_eq!(
            (
                stats.peak_buffer,
                stats.peak_heap,
                stats.candidate_visits,
                stats.heap_steps,
            ),
            (2, 1, 4, 0)
        );
    }

    let blocked = catch_unwind(AssertUnwindSafe(|| {
        run_with_scoped_remove(&groups, Duration::from_millis(20), |below| {
            let _held = groups.read();
            let _ = below(2);
        });
    }));
    assert!(blocked.is_err() && groups.is_empty());
}

#[cfg(feature = "controller")]
#[test]
fn lookups_at_or_under_cap_skip_top_and_bitset() {
    use kv_index::{ChainBlockMap, ChainIndex, GroupViews, ShardedChainIndex, StoredBlock};

    use crate::engine::overlap;

    let blks = [11u64, 22, 33].map(|h| StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: ContentHash(h),
    });
    let (full, unsharded) = (
        ShardedChainIndex::new(8, 128),
        ChainIndex::with_max_workers(1_024),
    );
    let (empty_g, unrel_g, all) = (GroupViews::new(), GroupViews::new(), [u64::MAX; 16]);
    let _ = unrel_g.get_or_create(999);
    let mut s_maps = Vec::with_capacity(1_024);
    for s in 0..8usize {
        for l in 0..128usize {
            let id = full
                .intern_worker_in(s, &format!("s-{s}-{l}"))
                .expect("sharded");
            let mut sm = ChainBlockMap::new();
            full.apply_stored(id, &blks[..2], None, &mut sm)
                .expect("store");
            s_maps.push((id, sm));
            let uid = unsharded
                .intern_worker(&format!("u-{s}-{l}"))
                .expect("plain");
            let mut um = ChainBlockMap::new();
            unsharded
                .apply_stored(uid, &blks[..2], None, &mut um)
                .expect("store");
        }
    }

    let all_ties: Vec<(u32, u32)> = (0..1_024u32).map(|w| (w, 2)).collect();
    for g in [&empty_g, &unrel_g] {
        let mut kept = Vec::new();
        overlap::deepest_sharded_within_groups(
            &full,
            2,
            g,
            |_| (0, false),
            &[11, 22],
            4,
            &all,
            1_024,
            &mut |_| panic!("all ties fit"),
            &mut kept,
        );
        let s = overlap::take_lookup_stats();
        assert_eq!(
            (kept, s.word_probes, s.peak_buffer, s.heap_steps),
            (all_ties.clone(), 0, 1_024, 0)
        );
    }
    let mut u_kept = Vec::new();
    overlap::deepest_within_groups(
        &unsharded,
        &unrel_g,
        &[11, 22],
        4,
        &all,
        1_024,
        &mut |_| panic!("all ties fit"),
        &mut u_kept,
    );
    let us = overlap::take_lookup_stats();
    assert_eq!(
        (u_kept, us.word_probes, us.peak_heap, us.candidate_visits),
        (all_ties.clone(), 0, 0, 2_048)
    );

    let cap_g = GroupViews::new();
    let v0 = cap_g.get_or_create(0);
    v0.learn(1, Some(kv_index::GroupKind::State), 4);
    v0.main_stored(None, &[(SequenceHash(99), ContentHash(99))]);
    v0.group_stored(1, &[SequenceHash(99)]);
    let mut capped = Vec::new();
    overlap::deepest_within_groups(
        &unsharded,
        &cap_g,
        &[11, 22],
        4,
        &[0b111],
        3,
        &mut |_| panic!("all ties fit"),
        &mut capped,
    );
    let cs = overlap::take_lookup_stats();
    assert_eq!(
        (capped, cs.word_probes, cs.peak_heap, cs.candidate_visits),
        (vec![(1, 2), (2, 2)], 0, 0, 6)
    );
    // Oversized group lookup caps worker 0 and pushes survivors into `Top` in one pass.
    let (mut over, mut over_asked) = (Vec::new(), Vec::new());
    overlap::deepest_within_groups(
        &unsharded,
        &cap_g,
        &[11, 22],
        4,
        &[0b111],
        1,
        &mut |n| {
            over_asked.push(n);
            1
        },
        &mut over,
    );
    let os = overlap::take_lookup_stats();
    assert_eq!(
        (over_asked, over, os.peak_heap, os.candidate_visits),
        (vec![2], vec![(2, 2)], 1, 6)
    );

    #[cfg(feature = "test-util")]
    {
        for g in [&empty_g, &unrel_g] {
            let mut compacted = Vec::new();
            overlap::deepest_of_within_groups(
                [(0, 0), (1, 2), (2, 0)],
                g,
                &[11, 22],
                4,
                &[0b111],
                3,
                &mut |_| panic!("fits cap"),
                &mut compacted,
            );
            let s = overlap::take_lookup_stats();
            assert_eq!(
                (compacted, s.word_probes, s.peak_heap, s.candidate_visits),
                (vec![(1, 2)], 0, 0, 6)
            );
        }
        // Duplicate IDs exist here only to exercise `Top::finish`'s nonempty fitting-ties loop.
        let mut dup_kept = Vec::new();
        overlap::deepest_of_within_groups(
            all_ties.iter().copied().chain(std::iter::once((0, 2))),
            &unrel_g,
            &[11, 22],
            4,
            &all,
            1_024,
            &mut |_| panic!("all ties fit"),
            &mut dup_kept,
        );
        assert_eq!(
            (dup_kept, overlap::take_lookup_stats().word_probes),
            (all_ties.clone(), 16)
        );
    }

    for s in [0usize, 2, 4, 6] {
        let (id, m) = &mut s_maps[s * 128];
        full.apply_stored(*id, &blks[2..], Some(SequenceHash(22)), m)
            .expect("ext");
    }
    let mixed_want: Vec<(u32, u32)> = (0..1_024u32)
        .map(|w| {
            (
                w,
                if matches!(w, 0 | 256 | 512 | 768) {
                    3
                } else {
                    2
                },
            )
        })
        .collect();
    for g in [&empty_g, &unrel_g] {
        let mut kept = Vec::new();
        overlap::deepest_sharded_within_groups(
            &full,
            2,
            g,
            |_| (0, false),
            &[11, 22, 33],
            4,
            &all,
            1_024,
            &mut |_| panic!("all ties fit"),
            &mut kept,
        );
        let probes = overlap::take_lookup_stats().word_probes;
        kept.sort_unstable();
        assert_eq!((kept, probes), (mixed_want.clone(), 0));
    }

    let wide = ShardedChainIndex::new(2, 16);
    for s in [0usize, 1] {
        for l in 0..2usize {
            let id = wide
                .intern_worker_in(s, &format!("w-{s}-{l}"))
                .expect("wide");
            wide.apply_stored(id, &blks[..2], None, &mut ChainBlockMap::new())
                .expect("wide store");
        }
    }
    let (mut wm, mut wk) = (vec![0u64; 34], Vec::new());
    (wm[0], wm[17]) = (0b11, 0b11);
    overlap::deepest_sharded_within_groups(
        &wide,
        17,
        &empty_g,
        |_| (0, false),
        &[11, 22],
        4,
        &wm,
        4,
        &mut |_| panic!("all ties fit"),
        &mut wk,
    );
    assert_eq!(
        (wk, overlap::take_lookup_stats().word_probes),
        (vec![(0, 2), (1, 2), (1088, 2), (1089, 2)], 0)
    );
    #[cfg(feature = "test-util")]
    {
        // Duplicate IDs here exercise the heap-backed path of `Top::finish`'s fitting-ties loop.
        let mut w_dup = Vec::new();
        overlap::deepest_of_within_groups(
            [(0, 2), (1, 2), (1088, 2), (1089, 2), (0, 2)],
            &empty_g,
            &[11, 22],
            4,
            &wm,
            4,
            &mut |_| panic!("all ties fit"),
            &mut w_dup,
        );
        assert_eq!(
            (w_dup, overlap::take_lookup_stats().word_probes),
            (vec![(0, 2), (1, 2), (1088, 2), (1089, 2)], 18)
        );
    }
}
