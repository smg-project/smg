//! One KV event batch at the gateway, a row a step: 88 blocks stored and 88 removed, of 16 and of
//! 64 tokens. The servicer's steps are `engine-servicer`'s bench of this name.
//!
//! Run: `cargo bench -p smg-worker --features runtime --bench kv_event_batch`. A row leaves its
//! state as it found it and is timed with `iter`, so a count of its instructions reads no set-up.
#![expect(
    clippy::expect_used,
    reason = "a benchmark stops on a batch it cannot build"
)]

use std::{hint::black_box, sync::Arc};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use kv_index::{
    ApplyError, ChainBlockMap, GroupViews, SequenceHash, ShardedChainIndex, StoredBlock,
    WorkerGroups,
};
use prost::{bytes::Bytes, Message};
use smg_worker::{
    common_proto::{
        kv_cache_event::Data, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent,
        KvCacheLocality, KvCacheTier, KvEventBatch,
    },
    kv_events::apply::{apply_batch_measured, BlockIndex, HeldBlocks, WorkerIndexState},
};

const BLOCKS: u64 = 88;
/// Chains the batches go round; each batch stores one and removes the one half a round behind.
const RING: u64 = 32;
/// Other workers that hold every chain, so a turn joins and leaves their runs and creates or frees
/// none. Without them, in `gateway_apply_sole_holder`, a turn frees a run and builds one.
const HOLDERS: usize = 19;
/// Indexes the applied batches go round. Each draws its own hash seeds, and a batch's cost moves
/// with them.
const LANES: usize = 32;
/// Tokens a block, and the bytes of a batch as sent: `engine-servicer`'s bench writes this size.
const SIZES: [(u64, usize); 2] = [(16, 6_430), (64, 18_837)];

struct Index {
    chains: ShardedChainIndex,
    groups: GroupViews,
}

#[derive(Default)]
struct Held(ChainBlockMap);

impl HeldBlocks for Held {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.0.contains_key(hash)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.0.iter().map(|(hash, _)| hash).collect()
    }
}

impl BlockIndex for Index {
    type Held = Held;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut Held,
    ) -> Result<(), ApplyError> {
        self.chains
            .apply_stored(worker, blocks, parent, &mut held.0)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut Held) {
        self.chains.apply_removed(worker, hashes, &mut held.0);
    }

    fn apply_cleared(&self, worker: u32, held: &mut Held) {
        self.chains.apply_cleared(worker, &mut held.0);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.groups.get_or_create(worker)
    }
}

fn mix(seed: u64) -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

fn block_hashes(chain: u64) -> impl Iterator<Item = i64> {
    (0..BLOCKS).map(move |block| mix(chain * BLOCKS + block + 1) as i64)
}

fn batch(chain: u64, block_size: u64) -> KvEventBatch {
    let blocks = block_hashes(chain)
        .zip(0..)
        .map(|(block_hash, block)| KvBlock {
            block_hash,
            token_ids: (block * block_size..(block + 1) * block_size)
                .map(|token| (mix((chain + 1) << 32 | token) % 150_000) as u32)
                .collect(),
            block_size: block_size as i32,
            ..KvBlock::default()
        })
        .collect();
    let stored = KvBlocksStored {
        blocks,
        tier: Some(KvCacheTier::Device as i32),
        medium: Some("GPU".to_string()),
        group_idx: Some(0),
        kv_cache_spec_kind: Some("full_attention".to_string()),
        locality: Some(KvCacheLocality::Local as i32),
        ..KvBlocksStored::default()
    };
    let removed = KvBlocksRemoved {
        block_hashes: block_hashes((chain + RING / 2) % RING).collect(),
        tier: Some(KvCacheTier::Device as i32),
        medium: Some("GPU".to_string()),
        group_idx: Some(0),
        locality: Some(KvCacheLocality::Local as i32),
        ..KvBlocksRemoved::default()
    };
    KvEventBatch {
        sequence_number: 1,
        timestamp: 1_700_000_000.0,
        events: vec![
            KvCacheEvent {
                event_id: 1,
                data: Some(Data::Stored(stored)),
            },
            KvCacheEvent {
                event_id: 2,
                data: Some(Data::Removed(removed)),
            },
        ],
        dp_rank: Some(0),
        publisher_incarnation: mix(0),
        ..KvEventBatch::default()
    }
}

fn batches(block_size: u64) -> Vec<KvEventBatch> {
    (0..RING).map(|chain| batch(chain, block_size)).collect()
}

fn apply(index: &Index, worker: u32, state: &mut WorkerIndexState<Held>, batch: &KvEventBatch) {
    black_box(apply_batch_measured(
        batch,
        "http://worker:8000",
        worker,
        index,
        state,
    ));
}

/// An index whose worker has read every batch once, and the batch it reads next.
struct Lane {
    index: Index,
    worker: u32,
    state: WorkerIndexState<Held>,
    turn: usize,
}

impl Lane {
    fn new(batches: &[KvEventBatch], holders: usize) -> Self {
        let index = Index {
            chains: ShardedChainIndex::new(1, 1024),
            groups: GroupViews::default(),
        };
        let worker = |name: &str| index.chains.intern_worker(name).expect("a worker id");
        for holder in 0..holders {
            let (id, mut state) = (
                worker(&format!("holder-{holder}")),
                WorkerIndexState::default(),
            );
            for batch in batches {
                let mut stores = batch.clone();
                stores.events.truncate(1);
                apply(&index, id, &mut state, &stores);
            }
        }
        let (worker, state) = (worker("worker"), WorkerIndexState::default());
        let mut lane = Self {
            index,
            worker,
            state,
            turn: 0,
        };
        batches.iter().for_each(|_| lane.next(batches));
        lane
    }

    fn next(&mut self, batches: &[KvEventBatch]) {
        apply(
            &self.index,
            self.worker,
            &mut self.state,
            &batches[self.turn],
        );
        self.turn = (self.turn + 1) % batches.len();
    }
}

fn benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("kv_event_batch");
    group.throughput(Throughput::Elements(BLOCKS * 2));
    for (block_size, wire_bytes) in SIZES {
        // The client's decoder reads a frame of this size from `Bytes`.
        let frame = Bytes::from(batch(0, block_size).encode_to_vec());
        assert_eq!(frame.len(), wire_bytes);
        group.bench_function(format!("gateway_decode/{block_size}_tokens"), |b| {
            b.iter(|| KvEventBatch::decode(frame.clone()).expect("decodes"));
        });
    }
    for (block_size, _) in SIZES {
        let batches = batches(block_size);
        for (row, holders) in [("gateway_apply", HOLDERS), ("gateway_apply_sole_holder", 0)] {
            let mut lanes: Vec<Lane> = (0..LANES).map(|_| Lane::new(&batches, holders)).collect();
            let lane = &mut lanes[0];
            let held = lane.index.chains.debug_blocks();
            let freed = lane.index.chains.stats().runs_died;
            batches.iter().for_each(|_| lane.next(&batches));
            assert_eq!(lane.state.blocks.len() as u64, BLOCKS * RING / 2);
            assert_eq!(
                lane.index.chains.debug_blocks(),
                held,
                "a round leaves the index as it was"
            );
            let freed = lane.index.chains.stats().runs_died - freed;
            // A store that meets a full slot table throws its new run back, which counts as freed too.
            if holders == 0 {
                assert!(freed >= batches.len(), "{freed} runs freed");
            } else {
                assert_eq!(freed, 0);
            }
            let mut at = 0;
            group.bench_function(format!("{row}/{block_size}_tokens"), |b| {
                b.iter(|| {
                    lanes[at].next(&batches);
                    at = (at + 1) % LANES;
                });
            });
        }
    }
    group.finish();
}

criterion_group!(kv_event_batch, benches);
criterion_main!(kv_event_batch);
