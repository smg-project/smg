//! Run: `cargo bench -p engine-servicer --bench kv_relay_apply`.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::print_stderr,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]

use std::{
    fs,
    hint::black_box,
    time::{Duration, Instant},
};

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use engine_servicer::{
    kv_events::{
        KvEventRelay, RankSource, RelayConfig, DEFAULT_HISTORY_BATCHES, DEFAULT_HISTORY_BYTES,
    },
    kv_history::{EncodedBatch, History},
    kv_state::LiveState,
    kv_wire::{Normalizer, WireBatch},
};
use engine_zmq_client::codec::TrailingTolerant;
use futures::StreamExt;
use prost::Message;
use serde_json::json;
use smg_grpc_client::common_proto;
use zeromq::{prelude::*, PubSocket, ZmqMessage};

const RANKS: i32 = 8;
const CHAINS_PER_RANK: u64 = 676_144 / BLOCKS_PER_BATCH as u64;
const BLOCKS_PER_BATCH: usize = 64;
const BLOCK_SIZE: usize = 16;
const ZMQ_BATCHES: u64 = 20_000;

fn hashes(rank: i32, chain: u64) -> Vec<i64> {
    let first = chain * BLOCKS_PER_BATCH as u64 + 1;
    (first..first + BLOCKS_PER_BATCH as u64)
        .map(|hash| (hash as i64) | (i64::from(rank) << 48))
        .collect()
}

fn token(seed: u64) -> u32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    (x & 0x7FFF) as u32
}

fn payload_with_bs(rank: i32, chain: u64, evict: Option<u64>, block_size: usize) -> Vec<u8> {
    let stored = hashes(rank, chain);
    let token_ids: Vec<u32> = (0..(BLOCKS_PER_BATCH * block_size) as u64)
        .map(|i| token(chain * 4_096 + i))
        .collect();
    let mut events = vec![json!({
        "type": "BlockStored",
        "block_hashes": stored,
        "parent_block_hash": null,
        "token_ids": token_ids,
        "block_size": block_size,
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    })];
    if let Some(old) = evict {
        events.push(json!({
            "type": "BlockRemoved",
            "block_hashes": hashes(rank, old),
            "medium": "GPU",
            "group_idx": 0,
        }));
    }
    rmp_serde::to_vec_named(&json!([1_700_000_000.0, events, rank])).expect("encodes")
}

fn payload(rank: i32, chain: u64, evict: Option<u64>) -> Vec<u8> {
    payload_with_bs(rank, chain, evict, BLOCK_SIZE)
}

struct Path {
    normalizer: Normalizer,
    history: History,
    state: Option<LiveState>,
    event_id: u64,
    seq: u64,
}

impl Path {
    fn new(with_state: bool) -> Self {
        Self {
            normalizer: Normalizer::new(),
            history: History::new(DEFAULT_HISTORY_BATCHES, DEFAULT_HISTORY_BYTES),
            state: with_state.then(LiveState::new),
            event_id: 0,
            seq: 0,
        }
    }

    fn apply(&mut self, payload: &[u8]) {
        let wire = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(payload)
            .expect("decodes")
            .0;
        self.seq += 1;
        let batch = self
            .normalizer
            .normalize_batch(wire, self.seq, &mut self.event_id);
        self.history.push(self.seq, EncodedBatch::new(&batch));
        if let Some(state) = &mut self.state {
            state.apply(&batch);
        }
    }

    fn fill(&mut self) {
        for chain in 0..CHAINS_PER_RANK {
            for rank in 0..RANKS {
                self.apply(&payload(rank, chain, None));
            }
        }
    }
}

fn rss_bytes() -> u64 {
    let status = fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .map_or(0, |kib| kib * 1024)
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn footprint() -> (Path, Path) {
    let live_blocks = u64::from(RANKS as u32) * CHAINS_PER_RANK * BLOCKS_PER_BATCH as u64;
    let baseline = rss_bytes();
    let started = Instant::now();
    let mut without = Path::new(false);
    without.fill();
    let fill_without = started.elapsed();
    let after_without = rss_bytes();
    let started = Instant::now();
    let mut with = Path::new(true);
    with.fill();
    let fill_with = started.elapsed();
    let after_with = rss_bytes();
    let history_and_normalizer = after_without.saturating_sub(baseline);
    let record = after_with
        .saturating_sub(after_without)
        .saturating_sub(history_and_normalizer);
    eprintln!(
        "footprint: {} ranks x {} live blocks ({} batches of {} blocks per rank)\n  \
         history + normalizer record: {:.0} MiB ({:.0} B per live block), filled in {:.1?} \
         ({:.0} blocks/s)\n  \
         live-block record on top:    {:.0} MiB ({:.0} B per live block), filled in {:.1?} \
         ({:.0} blocks/s)\n  \
         record entries {} (copies {}), history {} batches / {:.0} MiB encoded",
        RANKS,
        CHAINS_PER_RANK * BLOCKS_PER_BATCH as u64,
        CHAINS_PER_RANK,
        BLOCKS_PER_BATCH,
        mib(history_and_normalizer),
        history_and_normalizer as f64 / live_blocks as f64,
        fill_without,
        live_blocks as f64 / fill_without.as_secs_f64(),
        mib(record),
        record as f64 / live_blocks as f64,
        fill_with,
        live_blocks as f64 / fill_with.as_secs_f64(),
        with.state.as_ref().map_or(0, LiveState::entries),
        with.state.as_ref().map_or(0, LiveState::blocks),
        with.history.len(),
        mib(with.history.bytes() as u64),
    );
    (without, with)
}

fn relay_over_zmq_mode(content_hashes_only: Option<bool>) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let mut publisher = PubSocket::new();
        let endpoint = publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string();
        let relay = KvEventRelay::new(RelayConfig {
            sources: vec![RankSource {
                rank: 0,
                endpoint,
                replay_endpoint: None,
                topic: None,
            }],
            topic: "kv".to_string(),
            history_batches: DEFAULT_HISTORY_BATCHES,
            history_bytes: DEFAULT_HISTORY_BYTES,
            replay_timeout: Duration::from_secs(2),
            replay_idle: Duration::from_millis(250),
            load_tick: Duration::from_millis(100),
            heartbeat_interval: Duration::from_secs(1),
            heartbeat_backoff: Duration::from_secs(5),
        });
        relay.start();
        let frame = |seq: u64, body: &[u8]| {
            let mut message = ZmqMessage::from(b"kv".to_vec());
            message.push_back(seq.to_be_bytes().to_vec().into());
            message.push_back(body.to_vec().into());
            message
        };
        let ring: Vec<Vec<u8>> = (0..512u64).map(|chain| payload(0, chain, None)).collect();
        // The subscription lands a moment after the connect.
        for _ in 0..500 {
            publisher.send(frame(0, &ring[0])).await.expect("publish");
            if relay.counts().relayed >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(relay.counts().relayed, 1, "the relay joined the publisher");
        let drain_task = content_hashes_only.map(|flat| {
            let mut sub = Box::pin(
                relay
                    .subscribe(common_proto::SubscribeKvEventsRequest {
                        content_hashes_only: flat,
                        ..Default::default()
                    })
                    .expect("sub"),
            );
            #[expect(
                clippy::disallowed_methods,
                reason = "benchmark subscriber drain task; awaited below"
            )]
            tokio::spawn(async move {
                let mut last_seq = 0u64;
                while let Some(item) = sub.next().await {
                    let batch = item.expect("subscriber stream returned an error");
                    last_seq = batch.sequence_number;
                    if last_seq >= ZMQ_BATCHES {
                        break;
                    }
                }
                assert!(
                    last_seq >= ZMQ_BATCHES,
                    "subscriber stream ended early at sequence {last_seq} (expected {ZMQ_BATCHES})"
                );
            })
        });
        let started = Instant::now();
        for seq in 1..=ZMQ_BATCHES {
            publisher
                .send(frame(seq, &ring[(seq % 512) as usize]))
                .await
                .expect("publish");
        }
        let published = started.elapsed();
        if let Some(mut handle) = drain_task {
            let remaining = Duration::from_secs(120).saturating_sub(started.elapsed());
            let drained = tokio::time::timeout(remaining, &mut handle).await;
            if drained.is_err() {
                handle.abort();
            }
            drained
                .expect("relay over zmq drain task timed out")
                .expect("drain");
        }
        let counts = loop {
            let counts = relay.counts();
            if counts.relayed + counts.gap_batches_lost > ZMQ_BATCHES
                || started.elapsed() > Duration::from_secs(120)
            {
                break counts;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        let elapsed = started.elapsed();
        let blocks = (counts.relayed - 1) * BLOCKS_PER_BATCH as u64;
        let mode = match content_hashes_only {
            None => "0-sub",
            Some(false) => "1-legacy-sub",
            Some(true) => "1-flat-sub",
        };
        eprintln!(
            "relay over zmq ({mode}): {} batches of {} blocks published in {:.2?}, relayed {} in \
             {:.2?} ({:.0} batches/s, {:.0} blocks/s); publisher gaps {}, batches lost {}",
            ZMQ_BATCHES,
            BLOCKS_PER_BATCH,
            published,
            counts.relayed - 1,
            elapsed,
            (counts.relayed - 1) as f64 / elapsed.as_secs_f64(),
            blocks as f64 / elapsed.as_secs_f64(),
            counts.publisher_gaps,
            counts.gap_batches_lost,
        );
    });
}

fn relay_over_zmq() {
    relay_over_zmq_mode(None);
    relay_over_zmq_mode(Some(false));
    relay_over_zmq_mode(Some(true));
}

fn bench_apply(c: &mut Criterion, name: &str, mut path: Path) {
    let mut next = [CHAINS_PER_RANK; RANKS as usize];
    let mut rank = 0usize;
    let mut group = c.benchmark_group("relay_apply");
    group.throughput(Throughput::Elements(BLOCKS_PER_BATCH as u64));
    group.sample_size(30);
    group.bench_function(name, |b| {
        b.iter_batched(
            || {
                let r = rank;
                rank = (rank + 1) % RANKS as usize;
                let chain = next[r];
                next[r] += 1;
                payload(r as i32, chain, Some(chain - CHAINS_PER_RANK))
            },
            |payload| path.apply(&payload),
            BatchSize::SmallInput,
        );
    });
    group.finish();
    if let Some(state) = &path.state {
        assert_eq!(
            state.blocks(),
            u64::from(RANKS as u32) * CHAINS_PER_RANK * BLOCKS_PER_BATCH as u64,
            "the live set stayed at its size"
        );
    }
}

fn sample_batches(block_size: usize) -> (common_proto::KvEventBatch, common_proto::KvEventBatch) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let mut publisher = PubSocket::new();
        let endpoint = publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string();
        let relay = KvEventRelay::new(RelayConfig {
            sources: vec![RankSource {
                rank: 0,
                endpoint,
                replay_endpoint: None,
                topic: None,
            }],
            topic: "kv".to_string(),
            history_batches: DEFAULT_HISTORY_BATCHES,
            history_bytes: DEFAULT_HISTORY_BYTES,
            replay_timeout: Duration::from_secs(2),
            replay_idle: Duration::from_millis(250),
            load_tick: Duration::from_millis(100),
            heartbeat_interval: Duration::from_secs(1),
            heartbeat_backoff: Duration::from_secs(5),
        });
        relay.start();
        let frame = |seq: u64, body: &[u8]| {
            let mut message = ZmqMessage::from(b"kv".to_vec());
            message.push_back(seq.to_be_bytes().to_vec().into());
            message.push_back(body.to_vec().into());
            message
        };
        let prime = payload_with_bs(0, 0, None, block_size);
        for _ in 0..500 {
            publisher.send(frame(0, &prime)).await.expect("publish");
            if relay.counts().relayed >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(relay.counts().relayed, 1, "the relay joined the publisher");
        let mut legacy = Box::pin(
            relay
                .subscribe(common_proto::SubscribeKvEventsRequest {
                    content_hashes_only: false,
                    ..Default::default()
                })
                .expect("legacy"),
        );
        let mut fast = Box::pin(
            relay
                .subscribe(common_proto::SubscribeKvEventsRequest {
                    content_hashes_only: true,
                    ..Default::default()
                })
                .expect("fast"),
        );
        let read_timeout = Duration::from_secs(10);
        let _ = tokio::time::timeout(read_timeout, legacy.next())
            .await
            .expect("primed legacy batch timed out")
            .expect("open")
            .expect("batch");
        let _ = tokio::time::timeout(read_timeout, fast.next())
            .await
            .expect("primed fast batch timed out")
            .expect("open")
            .expect("batch");
        let sample = payload_with_bs(0, 2, Some(1), block_size);
        publisher.send(frame(1, &sample)).await.expect("publish");
        let legacy_batch = tokio::time::timeout(read_timeout, legacy.next())
            .await
            .expect("sample legacy batch timed out")
            .expect("open")
            .expect("batch");
        let fast_batch = tokio::time::timeout(read_timeout, fast.next())
            .await
            .expect("sample fast batch timed out")
            .expect("open")
            .expect("batch");
        (legacy_batch, fast_batch)
    })
}

fn bench_flat_wire(c: &mut Criterion) {
    let mut group = c.benchmark_group("flat_wire");
    group.throughput(Throughput::Elements(BLOCKS_PER_BATCH as u64));
    group.sample_size(50);
    for block_size in [16usize, 64] {
        let (legacy, flat) = sample_batches(block_size);
        let legacy_wire = legacy.encode_to_vec();
        let flat_wire = flat.encode_to_vec();
        eprintln!(
            "flat_wire bs={block_size}: legacy={} B, flat={} B ({:.2}x smaller)",
            legacy_wire.len(),
            flat_wire.len(),
            legacy_wire.len() as f64 / flat_wire.len() as f64,
        );
        group.bench_function(format!("prost_encode_legacy_bs{block_size}"), |b| {
            b.iter(|| black_box(&legacy).encode_to_vec());
        });
        group.bench_function(format!("prost_encode_flat_bs{block_size}"), |b| {
            b.iter(|| black_box(&flat).encode_to_vec());
        });
        group.bench_function(format!("prost_decode_legacy_bs{block_size}"), |b| {
            b.iter(|| {
                common_proto::KvEventBatch::decode(black_box(legacy_wire.as_slice()))
                    .expect("decodes")
            });
        });
        group.bench_function(format!("prost_decode_flat_bs{block_size}"), |b| {
            b.iter(|| {
                common_proto::KvEventBatch::decode(black_box(flat_wire.as_slice()))
                    .expect("decodes")
            });
        });
    }
    group.finish();
}

fn benches(c: &mut Criterion) {
    bench_flat_wire(c);
    relay_over_zmq();
    let (without, with) = footprint();
    bench_apply(c, "decode_normalize_push", without);
    bench_apply(c, "decode_normalize_push_record", with);
}

criterion_group!(relay, benches);
criterion_main!(relay);
