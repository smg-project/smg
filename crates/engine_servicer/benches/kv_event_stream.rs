//! Run: `cargo bench -p engine-servicer --bench kv_event_stream`.
#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    clippy::cast_precision_loss,
    reason = "benchmark binary stops on broken setup and prints summary counts"
)]

use std::{ops::RangeInclusive, time::Duration};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use engine_servicer::{ServicerConfig, VllmModelInfo, VllmServicerConfig, VllmServicerServer};
use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, MockEngineInput, MockEngineOutput},
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::{
            output::{EngineCoreOutputs, RequestBatchOutputs},
            stats::SchedulerStats,
        },
    },
    EngineId,
};
use serde_json::json;
use smg_grpc_client::VllmEngineClient;
use zeromq::{prelude::*, PubSocket, ZmqMessage};

const BLOCKS_PER_BATCH: usize = 4;
const BLOCK_SIZE: usize = 16;
const BURST_BATCHES: u64 = 1_000;
const RING_SIZE: usize = 64;

fn payload(chain: u64) -> Vec<u8> {
    let first = chain * BLOCKS_PER_BATCH as u64 + 1;
    let block_hashes: Vec<i64> = (first..first + BLOCKS_PER_BATCH as u64)
        .map(|h| h as i64)
        .collect();
    let token_ids: Vec<u32> = (0..(BLOCKS_PER_BATCH * BLOCK_SIZE) as u32)
        .map(|i| (chain as u32).wrapping_mul(31).wrapping_add(i) & 0x7FFF)
        .collect();
    let events = vec![json!({
        "type": "BlockStored",
        "block_hashes": block_hashes,
        "parent_block_hash": null,
        "token_ids": token_ids,
        "block_size": BLOCK_SIZE,
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    })];
    rmp_serde::to_vec_named(&json!([1_700_000_000.0, events, 0])).expect("encodes")
}

fn frame(seq: u64, body: &[u8]) -> ZmqMessage {
    let mut message = ZmqMessage::from(b"kv".to_vec());
    message.push_back(seq.to_be_bytes().to_vec().into());
    message.push_back(body.to_vec().into());
    message
}

fn scheduler_stats_output(step: u64) -> EngineCoreOutputs {
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 8 + (step % 4),
            num_waiting_reqs: step % 3,
            num_skipped_waiting_reqs: 0,
            kv_cache_usage: 0.40 + ((step % 5) as f64) * 0.02,
        }),
        ..Default::default()
    })
}

struct BurstCounts {
    received: u64,
    stamped: u64,
    load_only: u64,
    last_stamped: bool,
}

struct Bed {
    _dir: tempfile::TempDir,
    _engine_in: MockEngineInput,
    engine_out: MockEngineOutput,
    server: VllmServicerServer,
    publisher: PubSocket,
    client: VllmEngineClient,
    stream: tonic::Streaming<smg_grpc_client::common_proto::KvEventBatch>,
    ring: Vec<Vec<u8>>,
    next_seq: u64,
    stat_step: u64,
}

impl Bed {
    async fn start() -> Result<Self, String> {
        let dir = tempfile::tempdir().map_err(|err| format!("tempdir failed: {err}"))?;
        let handshake = format!("ipc://{}", dir.path().join("handshake").display());
        let mut publisher = PubSocket::new();
        let kv_endpoint = publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .map_err(|err| format!("publisher bind failed: {err}"))?
            .to_string();
        let servicer = ServicerConfig {
            engine_startup_timeout: Duration::from_secs(30),
            engine_startup_ceiling: None,
            ..ServicerConfig::new(
                "127.0.0.1:0",
                format!("ipc://{}", dir.path().join("engine").display()),
                &handshake,
            )
        };
        let server = VllmServicerServer::start(VllmServicerConfig {
            parallel_config: Default::default(),
            servicer,
            model: VllmModelInfo {
                model_path: "org/model".to_string(),
                served_model_name: "served".to_string(),
                tokenizer_path: "org/model".to_string(),
                is_generation: true,
                max_context_length: 4096,
                vocab_size: 1024,
                data_parallel_size: 1,
                kv_events_endpoint: kv_endpoint,
                kv_events_topic: "kv".to_string(),
                ..Default::default()
            },
            media_processor: None,
        })
        .map_err(|err| format!("servicer start failed: {err}"))?;
        let engine = connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            EngineCoreReadyResponse {
                vllm_version: "0.33.0".to_string(),
                ..default_ready_response()
            },
        )
        .await
        .map_err(|err| format!("mock engine handshake failed: {err}"))?;
        let (engine_in, mut engine_out) = engine.split();
        let ready_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        while !server.engine_ready() {
            if let Some(err) = server
                .last_error()
                .map_err(|err| format!("failed to read servicer error: {err}"))?
            {
                return Err(format!("servicer engine initialization failed: {err}"));
            }
            if !server.running() {
                return Err("servicer stopped before engine became ready".to_string());
            }
            if tokio::time::Instant::now() >= ready_deadline {
                return Err("timed out waiting for servicer engine to become ready".to_string());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        engine_out
            .send_outputs(&scheduler_stats_output(0))
            .await
            .map_err(|err| format!("initial scheduler stats publish failed: {err}"))?;
        let client = VllmEngineClient::connect(&format!("http://{}", server.address()))
            .await
            .map_err(|err| format!("client connect failed: {err}"))?;
        let mut stream = client
            .subscribe_kv_events_with_load_records(0)
            .await
            .map_err(|err| format!("subscribe failed: {err}"))?;
        let ring: Vec<Vec<u8>> = (0..RING_SIZE as u64).map(payload).collect();
        let mut primed = false;
        let mut reported = false;
        for _ in 0..500 {
            publisher
                .send(frame(0, &ring[0]))
                .await
                .map_err(|err| format!("prime publish failed: {err}"))?;
            match tokio::time::timeout(Duration::from_millis(20), stream.message()).await {
                Ok(Ok(Some(batch))) => {
                    if batch
                        .load
                        .as_ref()
                        .and_then(|load| load.dp_rank_count)
                        .is_some_and(|count| count > 0)
                    {
                        reported = true;
                    }
                    if !batch.events.is_empty() {
                        primed = true;
                        break;
                    }
                }
                Err(_) => {}
                Ok(Ok(None)) => return Err("kv event stream closed during priming".to_string()),
                Ok(Err(status)) => {
                    return Err(format!("kv event stream failed during priming: {status}"));
                }
            }
        }
        if !primed {
            return Err(
                "kv event stream did not deliver priming batch after 500 attempts".to_string(),
            );
        }
        let reported_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !reported {
            let message = tokio::time::timeout_at(reported_deadline, stream.message())
                .await
                .map_err(|_| {
                    "timed out waiting for reported engine load (dp_rank_count > 0) before measuring"
                        .to_string()
                })?
                .map_err(|status| format!("stream error waiting for reported load: {status}"))?;
            let Some(batch) = message else {
                return Err("kv event stream closed waiting for reported load".to_string());
            };
            if batch
                .load
                .as_ref()
                .and_then(|load| load.dp_rank_count)
                .is_some_and(|count| count > 0)
            {
                reported = true;
            }
        }
        Ok(Self {
            _dir: dir,
            _engine_in: engine_in,
            engine_out,
            server,
            publisher,
            client,
            stream,
            ring,
            next_seq: 1,
            stat_step: 0,
        })
    }

    async fn run_burst(&mut self, count: u64, attr_start: u64) -> Result<BurstCounts, String> {
        const CHUNK_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
        self.stat_step = self.stat_step.wrapping_add(1);
        self.engine_out
            .send_outputs(&scheduler_stats_output(self.stat_step))
            .await
            .map_err(|err| format!("scheduler stats publish failed: {err}"))?;
        let start = self.next_seq;
        let end = start + count - 1;
        self.next_seq = end + 1;
        let mut received = 0u64;
        let mut stamped = 0u64;
        let mut load_only = 0u64;
        let mut last_stamped = false;
        let mut seq = start;
        while seq <= end {
            let chunk_end = (seq + 63).min(end);
            for s in seq..=chunk_end {
                let body = &self.ring[(s as usize) % self.ring.len()];
                self.publisher
                    .send(frame(s, body))
                    .await
                    .map_err(|err| format!("publish batch {s} failed: {err}"))?;
            }
            let deadline = tokio::time::Instant::now() + CHUNK_DRAIN_TIMEOUT;
            let mut expected_seq = seq;
            while received <= chunk_end - start {
                let message = tokio::time::timeout_at(deadline, self.stream.message())
                    .await
                    .map_err(|_| {
                        format!(
                            "chunk drain timed out waiting for sequence {expected_seq} \
                             (chunk {seq}..={chunk_end}, received {received} of {})",
                            chunk_end - start + 1
                        )
                    })?
                    .map_err(|status| {
                        format!(
                            "stream error waiting for sequence {expected_seq} \
                             (chunk {seq}..={chunk_end}): {status}"
                        )
                    })?;
                let Some(batch) = message else {
                    return Err(format!(
                        "stream closed waiting for sequence {expected_seq} \
                         (chunk {seq}..={chunk_end})"
                    ));
                };
                if batch.load.as_ref().is_some_and(|load| load.load_only) {
                    if (attr_start..=end).contains(&batch.sequence_number) {
                        load_only += 1;
                    }
                    continue;
                }
                if batch.events.is_empty() {
                    continue;
                }
                if batch.sequence_number >= start {
                    if batch.sequence_number != expected_seq {
                        return Err(format!(
                            "missing sequence {expected_seq} in chunk {seq}..={chunk_end}: \
                             got sequence {}",
                            batch.sequence_number
                        ));
                    }
                    expected_seq += 1;
                    received += 1;
                    last_stamped = batch.load.is_some();
                    if last_stamped {
                        stamped += 1;
                    }
                }
            }
            seq = chunk_end + 1;
        }
        Ok(BurstCounts {
            received,
            stamped,
            load_only,
            last_stamped,
        })
    }

    async fn settle_load_only(
        &mut self,
        range: RangeInclusive<u64>,
        last_stamped: bool,
    ) -> Result<u64, String> {
        if last_stamped {
            return Ok(0);
        }
        const TAIL_SETTLE_TIMEOUT: Duration = Duration::from_millis(100);
        let deadline = tokio::time::Instant::now() + TAIL_SETTLE_TIMEOUT;
        let mut settled = 0u64;
        while let Ok(message) = tokio::time::timeout_at(deadline, self.stream.message()).await {
            let batch = message
                .map_err(|status| format!("stream error settling trailing refresh: {status}"))?
                .ok_or_else(|| "stream closed while settling trailing refresh".to_string())?;
            if batch.load.as_ref().is_some_and(|load| load.load_only)
                && range.contains(&batch.sequence_number)
            {
                settled += 1;
                break;
            }
        }
        Ok(settled)
    }

    fn stop(self) {
        drop(self.stream);
        drop(self.client);
        self.server
            .stop(Duration::from_secs(5))
            .expect("clean stop");
    }
}

fn bench_kv_event_stream(c: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    let mut bed = runtime.block_on(Bed::start()).expect("bench bed starts");
    let warm_start = bed.next_seq;
    let mut warm = runtime
        .block_on(bed.run_burst(BURST_BATCHES, warm_start))
        .expect("warmup burst succeeds");
    let warm_end = bed.next_seq - 1;
    warm.load_only += runtime
        .block_on(bed.settle_load_only(warm_start..=warm_end, warm.last_stamped))
        .expect("warmup tail settles");
    let warm_records = warm.stamped + warm.load_only;
    eprintln!(
        "kv_event_stream burst: received={} load_stamps={} refreshed={} total_records={} ({:.2}%)",
        warm.received,
        warm.stamped,
        warm.load_only,
        warm_records,
        (warm_records as f64 / warm.received as f64) * 100.0
    );

    let measured_start = bed.next_seq;
    let mut total_rx = 0u64;
    let mut total_stamped = 0u64;
    let mut total_load_only = 0u64;
    let mut last_stamped = true;
    let mut group = c.benchmark_group("kv_event_stream");
    group.throughput(Throughput::Elements(BURST_BATCHES));
    group.sample_size(20);
    group.bench_function("live_burst_1000_batches", |b| {
        b.iter(|| {
            let counts = runtime
                .block_on(bed.run_burst(BURST_BATCHES, measured_start))
                .expect("burst succeeds");
            total_rx += counts.received;
            total_stamped += counts.stamped;
            total_load_only += counts.load_only;
            last_stamped = counts.last_stamped;
        });
    });
    group.finish();
    if total_rx > 0 {
        let measured_end = bed.next_seq - 1;
        total_load_only += runtime
            .block_on(bed.settle_load_only(measured_start..=measured_end, last_stamped))
            .expect("measured tail settles");
    }
    let total_records = total_stamped + total_load_only;
    eprintln!(
        "kv_event_stream total: received={total_rx} load_stamps={total_stamped} \
         refreshed={total_load_only} total_records={total_records} ({:.2}%)",
        (total_records as f64 / total_rx.max(1) as f64) * 100.0
    );
    bed.stop();
}

criterion_group!(kv_stream, bench_kv_event_stream);
criterion_main!(kv_stream);
