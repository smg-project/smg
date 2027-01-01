//! Per-batch allocation pins for gRPC `SubscribeKvEvents` at 1, 2, and 4 subscribers over a
//! 64-block ZMQ publisher (`benches/kv_relay_apply.rs`). Clients read raw `Bytes` frames so client
//! decoding does not obscure servicer allocations.
#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it pins"
)]

mod common;

use std::{
    sync::{atomic::Ordering, Mutex, PoisonError},
    time::Duration,
};

use bytes::Buf;
use common::counting_alloc::{self, Counting};
use engine_servicer::{
    kv_events::{KvEventRelay, RankSource, RelayConfig},
    kv_history::{EncodedBatch, History},
    ServicerConfig, VllmModelInfo, VllmServicerConfig, VllmServicerServer,
};
use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, MockEngine},
    protocol::handshake::EngineCoreReadyResponse,
    EngineId,
};
use futures::StreamExt;
use prost::Message;
use serde_json::json;
use smg_grpc_client::common_proto::{self, kv_cache_event};
use tonic::{
    codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder},
    codegen::http::uri::PathAndQuery,
    transport::Channel,
    Request, Status, Streaming,
};
use zeromq::{prelude::*, PubSocket, ZmqMessage};

/// Global allocator counts are process-wide, so tests in this binary run one at a time.
static ONE_PIN_AT_A_TIME: Mutex<()> = Mutex::new(());

#[global_allocator]
static GLOBAL: Counting = Counting;

const BLOCKS_PER_BATCH: usize = 64;
const BLOCK_SIZE: usize = 16;
const TOKENS_PER_BATCH: usize = BLOCKS_PER_BATCH * BLOCK_SIZE;
const BATCHES: u64 = 64;
const FURTHER_SUBSCRIBER_CALLS_CEILING: usize = 4;
const FURTHER_SUBSCRIBER_BYTES_CEILING: usize = 1_024;
const UNTIL_DEADLINE: Duration = Duration::from_secs(10);

fn hashes(chain: u64) -> Vec<i64> {
    let first = chain * BLOCKS_PER_BATCH as u64 + 1;
    (first..first + BLOCKS_PER_BATCH as u64)
        .map(|hash| hash as i64)
        .collect()
}

fn token(seed: u64) -> u32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    (x & 0x7FFF) as u32
}

fn payload(chain: u64) -> Vec<u8> {
    let token_ids: Vec<u32> = (0..TOKENS_PER_BATCH as u64)
        .map(|i| token(chain * 4_096 + i))
        .collect();
    let events = vec![json!({
        "type": "BlockStored",
        "block_hashes": hashes(chain),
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

#[derive(Clone, Copy, Default)]
struct RawKvClientCodec;

impl Codec for RawKvClientCodec {
    type Encode = common_proto::SubscribeKvEventsRequest;
    type Decode = bytes::Bytes;
    type Encoder = RawRequestEncoder;
    type Decoder = RawBytesDecoder;

    fn encoder(&mut self) -> Self::Encoder {
        RawRequestEncoder
    }

    fn decoder(&mut self) -> Self::Decoder {
        RawBytesDecoder
    }
}

#[derive(Clone, Copy, Default)]
struct RawRequestEncoder;

impl Encoder for RawRequestEncoder {
    type Item = common_proto::SubscribeKvEventsRequest;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, buf: &mut EncodeBuf<'_>) -> Result<(), Status> {
        buf.reserve(item.encoded_len());
        item.encode_raw(buf);
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct RawBytesDecoder;

impl Decoder for RawBytesDecoder {
    type Item = bytes::Bytes;
    type Error = Status;

    fn decode(&mut self, buf: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Status> {
        Ok(Some(buf.copy_to_bytes(buf.remaining())))
    }
}

/// Read field 1 (`sequence_number`) from an encoded `KvEventBatch` without allocating.
fn encoded_sequence_number(mut payload: &[u8]) -> Option<u64> {
    if payload.is_empty() {
        return Some(0);
    }
    let (tag, wire_type) = prost::encoding::decode_key(&mut payload).ok()?;
    if tag == 1 && wire_type == prost::encoding::WireType::Varint {
        prost::encoding::decode_varint(&mut payload).ok()
    } else {
        Some(0)
    }
}

struct GrpcBed {
    publisher: PubSocket,
    server: VllmServicerServer,
    _engine: MockEngine,
    _dir: tempfile::TempDir,
    next_seq: u64,
    ring: Vec<Vec<u8>>,
}

impl GrpcBed {
    async fn start() -> Self {
        let mut publisher = PubSocket::new();
        let pub_endpoint = publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string();
        let dir = tempfile::tempdir().expect("tempdir");
        let handshake = format!("ipc://{}", dir.path().join("handshake").display());
        let servicer = ServicerConfig {
            engine_startup_timeout: Duration::from_secs(30),
            engine_startup_ceiling: None,
            engine_count: 1,
            ..ServicerConfig::new(
                "127.0.0.1:0",
                format!("ipc://{}", dir.path().join("engine").display()),
                handshake.clone(),
            )
        };
        let model = VllmModelInfo {
            model_path: "org/model".to_string(),
            served_model_name: "served".to_string(),
            tokenizer_path: "org/model".to_string(),
            is_generation: true,
            max_context_length: 4096,
            vocab_size: 1024,
            data_parallel_size: 1,
            kv_events_endpoint: pub_endpoint,
            kv_events_topic: "kv".to_string(),
            ..Default::default()
        };
        let server = VllmServicerServer::start(VllmServicerConfig {
            parallel_config: Default::default(),
            servicer,
            model,
            media_processor: None,
        })
        .expect("servicer starts");
        let engine = connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            EngineCoreReadyResponse {
                data_parallel_rank: 0,
                vllm_version: "0.33.0".to_string(),
                ..default_ready_response()
            },
        )
        .await
        .expect("mock engine handshakes");
        tokio::time::timeout(UNTIL_DEADLINE, async {
            while !server.engine_ready() || !server.kv_relay_subscribed() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("servicer ready");
        let ring: Vec<Vec<u8>> = (0..512u64).map(payload).collect();
        let mut bed = Self {
            publisher,
            server,
            _engine: engine,
            _dir: dir,
            next_seq: 1,
            ring,
        };
        let mut probe = bed.subscribe_raw().await;
        let mut seen = false;
        for _ in 0..500 {
            bed.publisher
                .send(frame(0, &bed.ring[0]))
                .await
                .expect("publish");
            if let Ok(Ok(Some(bytes))) =
                tokio::time::timeout(Duration::from_millis(20), probe.message()).await
            {
                if bytes.len() > 200 && encoded_sequence_number(&bytes) == Some(0) {
                    seen = true;
                    break;
                }
            }
        }
        assert!(seen, "the relay joined the publisher");
        drop(probe);
        bed
    }

    /// Run blocking server shutdown off the single-threaded client runtime so open HTTP/2 tasks can
    /// finish closing connections without stalling the 5 s drain grace.
    async fn stop(self) {
        let Self {
            server,
            _engine,
            _dir,
            ..
        } = self;
        tokio::task::spawn_blocking(move || server.stop(Duration::from_secs(5)).expect("stop"))
            .await
            .expect("stop task joined");
        drop(_engine);
        drop(_dir);
    }

    async fn subscribe_raw(&self) -> Streaming<bytes::Bytes> {
        let channel = Channel::from_shared(format!("http://{}", self.server.address()))
            .expect("uri")
            .connect()
            .await
            .expect("connect");
        let mut grpc = tonic::client::Grpc::new(channel);
        grpc.ready().await.expect("ready");
        let path = PathAndQuery::from_static("/vllm.grpc.engine.VllmEngine/SubscribeKvEvents");
        grpc.server_streaming(
            Request::new(common_proto::SubscribeKvEventsRequest::default()),
            path,
            RawKvClientCodec,
        )
        .await
        .expect("subscribed")
        .into_inner()
    }

    async fn publish(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        let body = &self.ring[(seq % 512) as usize];
        self.publisher
            .send(frame(seq, body))
            .await
            .expect("publish");
        seq
    }
}

async fn until_raw_counting_loads(
    stream: &mut Streaming<bytes::Bytes>,
    seq: u64,
    sample_counter: &mut u64,
) -> bytes::Bytes {
    let wait = async {
        loop {
            let bytes = stream
                .message()
                .await
                .expect("stream ok")
                .expect("stream open");
            if bytes.len() > 200 && encoded_sequence_number(&bytes) == Some(seq) {
                return bytes;
            }
            if let Ok(skipped) = common_proto::KvEventBatch::decode(bytes.as_ref()) {
                if skipped.load.is_some() {
                    *sample_counter += 1;
                }
            }
        }
    };
    tokio::time::timeout(UNTIL_DEADLINE, wait)
        .await
        .unwrap_or_else(|_| panic!("batch {seq} did not arrive within {UNTIL_DEADLINE:?}"))
}

async fn until_raw(stream: &mut Streaming<bytes::Bytes>, seq: u64) -> bytes::Bytes {
    let mut ignored = 0;
    until_raw_counting_loads(stream, seq, &mut ignored).await
}

async fn grpc_window(bed: &mut GrpcBed, streams: &mut [Streaming<bytes::Bytes>]) -> (usize, usize) {
    let sync = bed.publish().await;
    let mut sync_frames = Vec::with_capacity(streams.len());
    for stream in streams.iter_mut() {
        sync_frames.push(until_raw(stream, sync).await);
    }
    let before_calls = counting_alloc::total_calls();
    let before_bytes = counting_alloc::BYTES_TOTAL.load(Ordering::Relaxed);
    let mut last_frames = Vec::new();
    for step in 0..BATCHES {
        let seq = bed.publish().await;
        if step + 1 == BATCHES {
            for stream in streams.iter_mut() {
                last_frames.push(until_raw(stream, seq).await);
            }
        } else {
            for stream in streams.iter_mut() {
                until_raw(stream, seq).await;
            }
        }
    }
    let calls = counting_alloc::total_calls() - before_calls;
    let bytes = counting_alloc::BYTES_TOTAL.load(Ordering::Relaxed) - before_bytes;
    for frame in sync_frames {
        let decoded = common_proto::KvEventBatch::decode(frame).expect("valid sync batch");
        assert_eq!(decoded.sequence_number, sync);
        assert_ne!(decoded.publisher_incarnation, 0);
        assert!(!decoded.replayed);
    }
    let expected_seq = bed.next_seq - 1;
    for frame in last_frames {
        let decoded = common_proto::KvEventBatch::decode(frame).expect("valid KvEventBatch");
        assert_eq!(decoded.sequence_number, expected_seq);
        assert_ne!(decoded.publisher_incarnation, 0);
        assert!(!decoded.replayed);
        assert_eq!(decoded.events.len(), 1);
        let Some(kv_cache_event::Data::Stored(stored)) = &decoded.events[0].data else {
            panic!("expected Stored event");
        };
        assert_eq!(stored.blocks.len(), BLOCKS_PER_BATCH);
        assert!(stored
            .blocks
            .iter()
            .all(|block| block.token_ids.len() == BLOCK_SIZE));
    }
    (calls, bytes)
}

#[test]
fn a_subscriber_stream_allocates_this_much_per_relayed_batch() {
    let _one_at_a_time = ONE_PIN_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut per_batch_calls = Vec::new();
    let mut per_batch_bytes = Vec::new();
    for subscribers in [1usize, 2, 4] {
        let (calls, bytes) = runtime.block_on(async {
            let mut bed = GrpcBed::start().await;
            let mut streams: Vec<Streaming<bytes::Bytes>> = Vec::with_capacity(subscribers);
            for _ in 0..subscribers {
                streams.push(bed.subscribe_raw().await);
            }
            let counts = grpc_window(&mut bed, &mut streams).await;
            drop(streams);
            bed.stop().await;
            counts
        });
        per_batch_calls.push(calls / BATCHES as usize);
        per_batch_bytes.push(bytes / BATCHES as usize);
        eprintln!(
            "gRPC relayed {BLOCKS_PER_BATCH}-block batch at {subscribers} subscriber(s): {} alloc \
             calls, {} bytes",
            calls / BATCHES as usize,
            bytes / BATCHES as usize,
        );
    }
    let added_2nd = per_batch_calls[1].saturating_sub(per_batch_calls[0]);
    let added_2nd_to_4th_each = per_batch_calls[2].saturating_sub(per_batch_calls[0]) / 3;
    let added_bytes_2nd = per_batch_bytes[1].saturating_sub(per_batch_bytes[0]);
    let added_bytes_4th_each = per_batch_bytes[2].saturating_sub(per_batch_bytes[0]) / 3;
    eprintln!(
        "per further subscriber: 2nd adds {added_2nd} calls ({added_bytes_2nd} bytes); 2nd..4th \
         avg {added_2nd_to_4th_each} calls ({added_bytes_4th_each} bytes)"
    );
    assert!(
        added_2nd <= FURTHER_SUBSCRIBER_CALLS_CEILING,
        "2nd gRPC subscriber added {added_2nd} alloc calls per batch (ceiling \
         {FURTHER_SUBSCRIBER_CALLS_CEILING}: batches must be shared, not copied)"
    );
    assert!(
        added_2nd_to_4th_each <= FURTHER_SUBSCRIBER_CALLS_CEILING,
        "further gRPC subscribers (4 total) added {added_2nd_to_4th_each} alloc calls per batch \
         (ceiling {FURTHER_SUBSCRIBER_CALLS_CEILING}: batches must be shared, not copied)"
    );
    assert!(
        added_bytes_2nd <= FURTHER_SUBSCRIBER_BYTES_CEILING,
        "2nd gRPC subscriber added {added_bytes_2nd} bytes per batch (ceiling \
         {FURTHER_SUBSCRIBER_BYTES_CEILING})"
    );
    assert!(
        added_bytes_4th_each <= FURTHER_SUBSCRIBER_BYTES_CEILING,
        "further gRPC subscribers (4 total) added {added_bytes_4th_each} bytes per batch (ceiling \
         {FURTHER_SUBSCRIBER_BYTES_CEILING})"
    );
}

#[test]
#[ignore = "a cost, not a check"]
fn cost_per_relayed_batch() {
    let subscribers: usize = std::env::var("SUBSCRIBERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let batches: u64 = std::env::var("BATCHES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(BATCHES);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let mut bed = GrpcBed::start().await;
        let mut streams: Vec<Streaming<bytes::Bytes>> = Vec::with_capacity(subscribers);
        for _ in 0..subscribers {
            streams.push(bed.subscribe_raw().await);
        }
        let sync = bed.publish().await;
        for stream in &mut streams {
            until_raw(stream, sync).await;
        }
        for _ in 0..batches {
            let seq = bed.publish().await;
            for stream in &mut streams {
                until_raw(stream, seq).await;
            }
        }
        drop(streams);
        bed.server.stop(Duration::from_secs(5)).expect("stop");
    });
}

fn live_bytes() -> usize {
    counting_alloc::BYTES_TOTAL
        .load(Ordering::Relaxed)
        .saturating_sub(counting_alloc::BYTES_FREED.load(Ordering::Relaxed))
}

fn expected_grpc_batch(
    seq: u64,
    event_id: u64,
    incarnation: u64,
    replayed: bool,
    load: Option<common_proto::EngineLoad>,
) -> common_proto::KvEventBatch {
    let chain = seq % 512;
    let block_hashes = hashes(chain);
    let blocks = block_hashes
        .into_iter()
        .enumerate()
        .map(|(idx, block_hash)| {
            let start = idx * BLOCK_SIZE;
            let token_ids = (start..start + BLOCK_SIZE)
                .map(|i| token(chain * 4_096 + i as u64))
                .collect();
            common_proto::KvBlock {
                block_hash,
                token_ids,
                block_size: BLOCK_SIZE as i32,
                lora_id: None,
                cache_level: None,
                extra_keys: Vec::new(),
            }
        })
        .collect();
    common_proto::KvEventBatch {
        sequence_number: seq,
        timestamp: 1_700_000_000.0,
        events: vec![common_proto::KvCacheEvent {
            event_id,
            data: Some(kv_cache_event::Data::Stored(common_proto::KvBlocksStored {
                blocks,
                parent_block_hash: None,
                tier: Some(common_proto::KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                group_idx: Some(0),
                kv_cache_spec_kind: Some("full_attention".to_string()),
                locality: Some(common_proto::KvCacheLocality::Local as i32),
                ..Default::default()
            })),
        }],
        dp_rank: Some(0),
        snapshot: None,
        load,
        publisher_incarnation: incarnation,
        replayed,
    }
}

fn expected_idle_vllm_load(
    sample: u64,
    age_ms: u32,
    engine_silence_ms: Option<u32>,
    full_telemetry: bool,
) -> common_proto::EngineLoad {
    let mut record = common_proto::EngineLoad {
        running_requests: 0,
        waiting_requests: 0,
        waiting_uncached_tokens: Some(0),
        token_usage: 0.0,
        gen_throughput: 0.0,
        max_running_requests: 256,
        age_ms,
        sample,
        load_only: false,
        cache_hit_rate: Some(0.0),
        num_used_tokens: Some(0),
        max_total_num_tokens: Some(0),
        engine_silence_ms,
        engine_reports_steps: Some(false),
        prefill_pending_tokens: Some(0),
        dp_rank_count: Some(0),
        dp_rank_mask: Some(1),
        ..Default::default()
    };
    if !full_telemetry {
        smg_grpc_client::engine_load::core_only(&mut record);
    }
    record
}

#[test]
fn grpc_wire_bytes_match_prost_for_1_2_and_8_subscribers_and_mid_batch_drop() {
    let _one_at_a_time = ONE_PIN_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        for subscribers in [1usize, 2, 8] {
            let mut bed = GrpcBed::start().await;
            let mut fast: Vec<Streaming<bytes::Bytes>> = Vec::with_capacity(subscribers);
            for _ in 0..subscribers {
                fast.push(bed.subscribe_raw().await);
            }
            let mut slow = bed.subscribe_raw().await;
            let mut leaving = Some(bed.subscribe_raw().await);

            let mut fast_samples = vec![0u64; subscribers];
            let mut slow_samples = 0u64;
            let mut leaving_samples = 0u64;
            let mut expected_incarnation = None;

            let mut check_frame = |frame: &bytes::Bytes,
                                   seq: u64,
                                   event_id: u64,
                                   replayed: bool,
                                   sample_counter: &mut u64,
                                   must_have_load: bool| {
                let decoded =
                    common_proto::KvEventBatch::decode(frame.as_ref()).expect("valid KvEventBatch");
                assert_ne!(decoded.publisher_incarnation, 0);
                let inc = *expected_incarnation.get_or_insert(decoded.publisher_incarnation);
                if let Some(ref actual_load) = decoded.load {
                    assert!(actual_load.age_ms <= 5_000, "unexpected queue age");
                    if let Some(silence) = actual_load.engine_silence_ms {
                        assert!(silence <= 30_000, "unexpected silence");
                    }
                    *sample_counter += 1;
                    let full = expected_grpc_batch(
                        seq,
                        event_id,
                        inc,
                        replayed,
                        Some(expected_idle_vllm_load(
                            *sample_counter,
                            actual_load.age_ms,
                            actual_load.engine_silence_ms,
                            true,
                        )),
                    )
                    .encode_to_vec();
                    if *sample_counter == 1 {
                        assert_eq!(
                            frame.as_ref(),
                            full.as_slice(),
                            "first stamped gRPC frame seq {seq} must carry full telemetry ({subscribers} subs)"
                        );
                    } else {
                        let core = expected_grpc_batch(
                            seq,
                            event_id,
                            inc,
                            replayed,
                            Some(expected_idle_vllm_load(
                                *sample_counter,
                                actual_load.age_ms,
                                actual_load.engine_silence_ms,
                                false,
                            )),
                        )
                        .encode_to_vec();
                        assert!(
                            frame.as_ref() == core.as_slice() || frame.as_ref() == full.as_slice(),
                            "gRPC wire bytes for seq {seq} must match core-only or 1 s full-telemetry prost reference ({subscribers} subs)"
                        );
                    }
                } else {
                    assert!(
                        !must_have_load,
                        "seq {seq} must carry field 8 (load) on the wire ({subscribers} subs)"
                    );
                    let expected = expected_grpc_batch(seq, event_id, inc, replayed, None);
                    assert_eq!(
                        frame.as_ref(),
                        expected.encode_to_vec().as_slice(),
                        "gRPC wire bytes for seq {seq} must match independent prost reference \
                         ({subscribers} subs)"
                    );
                }
            };

            // Every subscriber receives seq 0 from initial history catch-up with field 8 (load)
            // guaranteed present (sample 1) and `replayed = true`.
            for (idx, stream) in fast.iter_mut().enumerate() {
                let frame = until_raw_counting_loads(stream, 0, &mut fast_samples[idx]).await;
                check_frame(&frame, 0, 1, true, &mut fast_samples[idx], true);
            }
            let frame0_slow = until_raw_counting_loads(&mut slow, 0, &mut slow_samples).await;
            check_frame(&frame0_slow, 0, 1, true, &mut slow_samples, true);
            let frame0_leaving =
                until_raw_counting_loads(leaving.as_mut().expect("open"), 0, &mut leaving_samples)
                    .await;
            check_frame(&frame0_leaving, 0, 1, true, &mut leaving_samples, true);

            let sync = bed.publish().await;
            for (idx, stream) in fast.iter_mut().enumerate() {
                let frame = until_raw_counting_loads(stream, sync, &mut fast_samples[idx]).await;
                check_frame(&frame, sync, sync + 1, false, &mut fast_samples[idx], false);
            }
            let sync_slow = until_raw_counting_loads(&mut slow, sync, &mut slow_samples).await;
            check_frame(&sync_slow, sync, sync + 1, false, &mut slow_samples, false);
            let sync_leaving = until_raw_counting_loads(
                leaving.as_mut().expect("open"),
                sync,
                &mut leaving_samples,
            )
            .await;
            check_frame(
                &sync_leaving,
                sync,
                sync + 1,
                false,
                &mut leaving_samples,
                false,
            );

            let mut published = Vec::new();
            for step in 0..12u64 {
                let seq = bed.publish().await;
                published.push(seq);
                for (idx, stream) in fast.iter_mut().enumerate() {
                    let frame = until_raw_counting_loads(stream, seq, &mut fast_samples[idx]).await;
                    check_frame(&frame, seq, seq + 1, false, &mut fast_samples[idx], false);
                    if step == 4 && idx == subscribers / 2 {
                        drop(leaving.take());
                    }
                }
                if step < 4 {
                    let frame = until_raw_counting_loads(
                        leaving.as_mut().expect("open"),
                        seq,
                        &mut leaving_samples,
                    )
                    .await;
                    check_frame(&frame, seq, seq + 1, false, &mut leaving_samples, false);
                }
            }

            for &seq in &published {
                let frame = until_raw_counting_loads(&mut slow, seq, &mut slow_samples).await;
                check_frame(&frame, seq, seq + 1, false, &mut slow_samples, false);
            }
            assert!(fast_samples.iter().all(|&n| n >= 1));
            assert!(slow_samples >= 1);
            assert!(leaving_samples >= 1);

            drop(fast);
            drop(slow);
            bed.stop().await;
        }
    });
}

#[test]
fn shared_batch_heap_is_freed_when_last_subscriber_drops() {
    let _one_at_a_time = ONE_PIN_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let large_blocks: Vec<common_proto::KvBlock> = (0..8_192i64)
        .map(|i| common_proto::KvBlock {
            block_hash: i + 1,
            token_ids: vec![20_000 + (i as u32 % 10_000); BLOCK_SIZE],
            block_size: BLOCK_SIZE as i32,
            ..Default::default()
        })
        .collect();
    let large_batch = common_proto::KvEventBatch {
        sequence_number: 1,
        timestamp: 1_700_000_000.0,
        events: vec![common_proto::KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Stored(common_proto::KvBlocksStored {
                blocks: large_blocks,
                medium: Some("GPU".to_string()),
                ..Default::default()
            })),
        }],
        dp_rank: Some(0),
        ..Default::default()
    };
    let expected_encoded_len = large_batch.encoded_len();
    assert!(expected_encoded_len > 256 * 1024);

    let baseline = live_bytes();
    let encoded = EncodedBatch::new(&large_batch);
    let after_encode = live_bytes();
    assert!(
        after_encode >= baseline + expected_encoded_len - 16 * 1024,
        "encoded batch must be allocated on heap"
    );

    let mut history = History::new(1, usize::MAX);
    history.push(1, encoded.clone());
    let mut subscriber_clones = vec![encoded.clone(), encoded.clone(), encoded.clone(), encoded];
    let after_sharing = live_bytes();
    assert!(
        after_sharing.saturating_sub(after_encode) < 16 * 1024,
        "history + 4 subscribers must share one buffer, added {} B",
        after_sharing.saturating_sub(after_encode)
    );

    // Evict seq 1 from history; subscribers still hold it alive.
    let tiny = EncodedBatch::new(&common_proto::KvEventBatch {
        sequence_number: 2,
        dp_rank: Some(0),
        ..Default::default()
    });
    history.push(2, tiny);
    for remaining in (1..4).rev() {
        subscriber_clones.pop();
        let still_held = live_bytes();
        assert!(
            still_held >= baseline + expected_encoded_len - 32 * 1024,
            "shared buffer must stay allocated while {remaining} subscriber(s) still hold it"
        );
    }

    // Last subscriber drops: shared heap buffer must be freed immediately.
    subscriber_clones.clear();
    let after_last_drop = live_bytes();
    assert!(
        after_encode.saturating_sub(after_last_drop) >= expected_encoded_len - 32 * 1024,
        "shared buffer ({expected_encoded_len} B) was not freed on last subscriber drop: \
         before={after_encode}, after={after_last_drop}"
    );
    drop(history);
}

#[test]
fn slow_subscriber_memory_stays_within_history_and_channel_bound() {
    let _one_at_a_time = ONE_PIN_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let ring: Vec<Vec<u8>> = (0..256u64).map(payload).collect();
        let mut live_by_slow_count = Vec::new();
        // Publish 4,096 + 1,536 = 5,632 batches (> LIVE_CHANNEL = 4,096) while slow subscribers
        // read nothing; memory must stay bounded by history + LIVE_CHANNEL, and 8 slow subscribers
        // must not multiply memory over 1 slow subscriber.
        let history_bytes = 256 * 1024;
        for slow_subscribers in [1usize, 8] {
            let mut publisher = PubSocket::new();
            let endpoint = publisher
                .bind("tcp://127.0.0.1:0")
                .await
                .expect("bind")
                .to_string();
            let relay = KvEventRelay::new(RelayConfig {
                sources: vec![RankSource {
                    rank: 0,
                    endpoint,
                    replay_endpoint: None,
                    topic: None,
                }],
                topic: "kv".to_string(),
                history_batches: 32,
                history_bytes,
                replay_timeout: Duration::from_secs(2),
                replay_idle: Duration::from_millis(250),
                load_tick: Duration::from_secs(60),
                heartbeat_interval: Duration::from_secs(60),
                heartbeat_backoff: Duration::from_secs(60),
            });
            relay.start();
            let mut probe = relay
                .subscribe(common_proto::SubscribeKvEventsRequest::default())
                .expect("probe");
            let mut seen = false;
            for _ in 0..500 {
                publisher.send(frame(0, &ring[0])).await.expect("prime");
                if let Ok(Some(Ok(batch))) =
                    tokio::time::timeout(Duration::from_millis(20), probe.next()).await
                {
                    if batch.sequence_number == 0 {
                        seen = true;
                        break;
                    }
                }
            }
            drop(probe);
            assert!(seen, "relay joined publisher");
            assert_eq!(relay.counts().relayed, 1);

            let mut fast = relay
                .subscribe(common_proto::SubscribeKvEventsRequest::default())
                .expect("fast");
            let mut slow: Vec<_> = (0..slow_subscribers)
                .map(|_| {
                    relay
                        .subscribe(common_proto::SubscribeKvEventsRequest::default())
                        .expect("slow")
                })
                .collect();
            let first = tokio::time::timeout(UNTIL_DEADLINE, fast.next())
                .await
                .expect("prime fast")
                .expect("open")
                .expect("ok");
            assert_eq!(first.sequence_number, 0);

            async fn publish_and_drain(
                publisher: &mut PubSocket,
                fast: &mut futures::stream::BoxStream<
                    'static,
                    Result<common_proto::KvEventBatch, Status>,
                >,
                ring: &[Vec<u8>],
                seq: &mut u64,
                count: usize,
            ) {
                let mut left = count;
                while left > 0 {
                    let chunk = left.min(64);
                    for _ in 0..chunk {
                        let body = &ring[(*seq % ring.len() as u64) as usize];
                        publisher.send(frame(*seq, body)).await.expect("pub");
                        *seq += 1;
                    }
                    for _ in 0..chunk {
                        let _ = tokio::time::timeout(UNTIL_DEADLINE, fast.next())
                            .await
                            .expect("drain")
                            .expect("open")
                            .expect("ok");
                    }
                    left -= chunk;
                }
            }

            // Warm up LiveState (all 256 ring hashes) before snapshotting baseline.
            let mut seq = 1u64;
            publish_and_drain(&mut publisher, &mut fast, &ring, &mut seq, 256).await;
            let baseline = live_bytes();

            // Fill all 4,096 slots of the live broadcast channel while `slow` stays idle.
            publish_and_drain(&mut publisher, &mut fast, &ring, &mut seq, 4_096).await;
            let after_full_channel = live_bytes().saturating_sub(baseline);
            // Publish 1,536 more batches (~5 MiB encoded) past the 4,096-slot channel cap;
            // live memory must stay flat (bounded by history + LIVE_CHANNEL).
            publish_and_drain(&mut publisher, &mut fast, &ring, &mut seq, 1_536).await;
            let after_second_burst = live_bytes().saturating_sub(baseline);
            let steady_growth = after_second_burst.saturating_sub(after_full_channel);
            eprintln!(
                "slow subscriber(s)={slow_subscribers}: after 4,096={after_full_channel} B, \
                 after +1,536={after_second_burst} B, growth={steady_growth} B"
            );
            assert!(
                steady_growth < 512 * 1024,
                "slow subscriber ({slow_subscribers} idle) caused unbounded heap growth across \
                 post-cap 1,536-batch burst: full={after_full_channel} B, \
                 after={after_second_burst} B"
            );
            // All stalled subscribers must receive DATA_LOSS (lagged past history) when polled.
            for stream in &mut slow {
                // Skip seq 0 from initial history replay, then observe DATA_LOSS.
                let mut saw_data_loss = false;
                for _ in 0..4 {
                    match tokio::time::timeout(UNTIL_DEADLINE, stream.next())
                        .await
                        .expect("slow poll")
                    {
                        Some(Ok(_)) => continue,
                        Some(Err(status)) if status.code() == tonic::Code::DataLoss => {
                            saw_data_loss = true;
                            break;
                        }
                        other => panic!("unexpected slow subscriber result: {other:?}"),
                    }
                }
                assert!(saw_data_loss, "slow subscriber must observe DATA_LOSS");
            }
            live_by_slow_count.push(after_second_burst);
            drop(slow);
            drop(fast);
            drop(relay);
        }

        let extra_for_7_more = live_by_slow_count[1].saturating_sub(live_by_slow_count[0]);
        assert!(
            extra_for_7_more < 512 * 1024,
            "7 extra slow subscribers added {extra_for_7_more} B (must share channel/history \
             buffers rather than holding per-subscriber copies)"
        );
    });
}

#[test]
fn large_8mib_subscribe_request_does_not_multiply_allocations() {
    let _one_at_a_time = ONE_PIN_AT_A_TIME
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        struct RawVecCodec;
        struct RawVecEncoder;
        impl Encoder for RawVecEncoder {
            type Item = Vec<u8>;
            type Error = Status;
            fn encode(&mut self, item: Self::Item, buf: &mut EncodeBuf<'_>) -> Result<(), Status> {
                use bytes::BufMut as _;
                buf.reserve(item.len());
                buf.put_slice(&item);
                Ok(())
            }
        }
        impl Codec for RawVecCodec {
            type Encode = Vec<u8>;
            type Decode = bytes::Bytes;
            type Encoder = RawVecEncoder;
            type Decoder = RawBytesDecoder;
            fn encoder(&mut self) -> Self::Encoder {
                RawVecEncoder
            }
            fn decoder(&mut self) -> Self::Decoder {
                RawBytesDecoder
            }
        }

        let bed = GrpcBed::start().await;
        let channel = Channel::from_shared(format!("http://{}", bed.server.address()))
            .expect("uri")
            .connect()
            .await
            .expect("connect");

        let pad_len: usize = 8 * 1024 * 1024;
        let mut payload = Vec::with_capacity(pad_len + 16);
        prost::encoding::encode_key(99, prost::encoding::WireType::LengthDelimited, &mut payload);
        prost::encoding::encode_varint(pad_len as u64, &mut payload);
        payload.resize(payload.len() + pad_len, 0);

        let before = counting_alloc::BYTES_TOTAL.load(Ordering::Relaxed);
        let mut grpc = tonic::client::Grpc::new(channel);
        grpc.ready().await.expect("ready");
        let path = PathAndQuery::from_static("/vllm.grpc.engine.VllmEngine/SubscribeKvEvents");
        let mut stream = grpc
            .server_streaming(Request::new(payload), path, RawVecCodec)
            .await
            .expect("8 MiB subscribe ok")
            .into_inner();
        let first = until_raw(&mut stream, 0).await;
        let allocated = counting_alloc::BYTES_TOTAL.load(Ordering::Relaxed) - before;
        eprintln!("8 MiB SubscribeKvEvents request total allocated: {allocated} B");
        assert!(!first.is_empty());
        // Client + server together must stay near 2-3x of the 8 MiB request (no geometric growth +
        // double decode copy that blew up to 66 MiB).
        assert!(
            allocated < 36 * 1024 * 1024,
            "8 MiB SubscribeKvEvents request allocated {allocated} B (expected < 36 MiB)"
        );
        drop(stream);
        drop(grpc);
        bed.stop().await;
    });
}
