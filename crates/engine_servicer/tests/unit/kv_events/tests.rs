use std::{
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use engine_zmq_client::mock_engine::MOCK_DEADLINE;
use futures::{future::BoxFuture, StreamExt};
use smg_grpc_client::common_proto::{kv_cache_event, KvCacheLocality, KvCacheTier};
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};
use zeromq::{PubSocket, RouterSocket, SocketEvent};

use super::{golden, *};
use crate::{kv_state::CHUNK_BLOCKS, kv_wire::WireBatch, testing};

mod load_stamps;
mod replay_live_read;
mod replayed_join;
mod slow_subscriber;

struct FixedLoads {
    rank: i32,
    record: common::EngineLoad,
    sampled_at: Instant,
    engine: EngineLink,
}

impl RankLoads for FixedLoads {
    fn rank_load_with_status(&self, dp_rank: Option<i32>) -> Option<(common::EngineLoad, Sample)> {
        (dp_rank.is_none() || dp_rank == Some(self.rank)).then(|| {
            (
                self.record.clone(),
                Some(crate::load_report::ReportedSample {
                    received_at: self.sampled_at,
                    age: Duration::ZERO,
                    measured_at: tokio::time::Instant::now(),
                }),
            )
        })
    }

    fn engine_link(&self) -> &EngineLink {
        &self.engine
    }

    fn rank_count(&self) -> usize {
        1
    }

    fn managed_ranks(&self) -> std::borrow::Cow<'_, [i32]> {
        std::borrow::Cow::Owned(vec![self.rank])
    }
}

#[test]
fn load_from_state_adds_the_links_liveness_and_ends_with_the_state() {
    let state = Arc::new(FixedLoads {
        rank: 1,
        record: common::EngineLoad {
            running_requests: 3,
            engine_silence_ms: Some(7),
            engine_reports_steps: Some(true),
            prefill_pending_tokens: Some(11),
            ..common::EngineLoad::default()
        },
        sampled_at: Instant::now(),
        engine: EngineLink::default(),
    });
    assert_eq!(state.engine.output_silence_ms(), None, "a fresh link");
    let source = LoadFromState(Arc::downgrade(&state));
    let record = source.load(Some(1)).expect("the state's record");
    assert_eq!(record.running_requests, 3);
    assert_eq!(record.dp_rank_count, Some(1));
    assert_eq!(record.dp_rank_mask, Some(0b10));
    assert_eq!(
        record.engine_silence_ms, None,
        "the link's silence, not the stale figure"
    );
    assert_eq!(
        record.engine_reports_steps, None,
        "the link's step reporting"
    );
    assert_eq!(
        record.prefill_pending_tokens, None,
        "the link's prefill backlog"
    );
    assert!(
        source.load(Some(0)).is_none(),
        "a rank the state has no record for"
    );
    drop(state);
    assert!(
        source.load(None).is_none(),
        "nothing after the state is gone"
    );
}

fn decode(hex: &str) -> WireBatch {
    rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&golden::bytes(hex))
        .expect("golden batch decodes")
        .0
}

fn convert_batch(
    batch: WireBatch,
    sequence_number: u64,
    event_id: &mut u64,
) -> common::KvEventBatch {
    Normalizer::new().normalize_batch(batch, sequence_number, event_id)
}

fn stored(event: &common::KvCacheEvent) -> &common::KvBlocksStored {
    match &event.data {
        Some(kv_cache_event::Data::Stored(stored)) => stored,
        other => panic!("expected a stored event, got {other:?}"),
    }
}

fn block(block_hash: i64, token_ids: Vec<u32>, lora_id: Option<i64>) -> common::KvBlock {
    common::KvBlock {
        block_hash,
        block_size: i32::try_from(token_ids.len()).unwrap(),
        token_ids,
        lora_id,
        cache_level: None,
        ..Default::default()
    }
}

#[test]
fn the_relay_starts_at_boot_unless_told_to_wait() {
    assert!(starts_at_boot(None));
    assert!(starts_at_boot(Some("")));
    assert!(starts_at_boot(Some("eager")));
    assert!(!starts_at_boot(Some("lazy")));
    assert!(!starts_at_boot(Some(" Lazy ")));
}

fn relay_dialling(endpoint: &str) -> Arc<KvEventRelay> {
    KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint: endpoint.to_string(),
            replay_endpoint: None,
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches: 100,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: DEFAULT_LOAD_TICK,
        heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
    })
}

/// The relay's own knock every second joins a late-bound publisher; the ZMQ crate's back-off (50 ms
/// doubling to 30 s) would join too late.
#[tokio::test]
async fn a_publisher_bound_after_the_relays_start_is_joined_within_a_second() {
    let endpoint = format!(
        "tcp://127.0.0.1:{}",
        portpicker::pick_unused_port().expect("a free publisher port")
    );
    let relay = relay_dialling(&endpoint);
    assert!(relay.subscribed(), "nothing to wait for before the start");
    relay.start();
    assert!(!relay.subscribed(), "dialling a port nobody has bound");
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert!(!relay.subscribed(), "still nobody bound");
    let mut publisher = PubSocket::new();
    publisher.bind(&endpoint).await.expect("publisher binds");
    let bound = Instant::now();
    while !relay.subscribed() {
        assert!(
            bound.elapsed() < Duration::from_millis(1_500),
            "the relay took {:?} to join a publisher bound after its start",
            bound.elapsed()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let batch1 = golden::bytes(golden::BATCH1);
    for _ in 0..250 {
        publisher
            .send(golden::frame(b"kv", 0, &batch1))
            .await
            .expect("publish");
        if relay.counts().relayed >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(relay.counts().relayed, 1, "the first batch after the join");
}

#[tokio::test]
async fn a_relay_that_gave_up_has_nothing_to_wait_for() {
    let relay = relay_dialling("bogus://nowhere");
    relay.start();
    for _ in 0..250 {
        if relay.subscribed() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(relay.subscribed(), "the task gave up and said so");
    let refused = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .err()
        .expect("a down relay refuses");
    assert_eq!(refused.code(), tonic::Code::FailedPrecondition);
    assert!(refused.message().contains("is down"), "{refused}");
}

#[tokio::test]
async fn a_latched_relay_failure_returns_failed_precondition_and_stops_open_streams() {
    let relay = relay_dialling("bogus://nowhere");
    let request = common::SubscribeKvEventsRequest {
        start_sequence_number: 0,
        load_records_before_first_batch: false,
        loads_only: false,
        content_hashes_only: false,
        publisher_incarnation: 0,
    };
    let mut open = relay
        .subscribe(request)
        .expect("subscribe before dial finishes");
    let mid_stream = timeout(MOCK_DEADLINE, open.next())
        .await
        .expect("open stream terminates when dial fails")
        .expect("stream yields status")
        .expect_err("failed relay ends stream with error");
    assert_eq!(mid_stream.code(), tonic::Code::FailedPrecondition);
    assert!(mid_stream.message().contains("is down"), "{mid_stream}");

    let later = relay
        .subscribe(request)
        .err()
        .expect("a latched failed relay refuses later subscribers");
    assert_eq!(later.code(), tonic::Code::FailedPrecondition);
    assert!(later.message().contains("is down"), "{later}");
}

#[test]
fn endpoint_for_rank_mirrors_the_python_helper() {
    assert_eq!(endpoint_for_rank("tcp://*:5557", 0), "tcp://127.0.0.1:5557");
    assert_eq!(
        endpoint_for_rank("tcp://0.0.0.0:5557", 0),
        "tcp://127.0.0.1:5557"
    );
    assert_eq!(endpoint_for_rank("tcp://*:5557", 2), "tcp://127.0.0.1:5559");
    assert_eq!(endpoint_for_rank("tcp://[::]:5557", 0), "tcp://[::1]:5557");
    assert_eq!(endpoint_for_rank("tcp://[::]:5557", 2), "tcp://[::1]:5559");
    assert_eq!(endpoint_for_rank("tcp://:::5557", 0), "tcp://[::1]:5557");
    assert_eq!(
        endpoint_for_rank("tcp://10.0.0.1:5557", 1),
        "tcp://10.0.0.1:5558"
    );
    assert_eq!(
        endpoint_for_rank("tcp://[fd00::5]:5557", 1),
        "tcp://[fd00::5]:5558"
    );
    assert_eq!(endpoint_for_rank("tcp://host:port", 1), "tcp://host:port");
    assert_eq!(endpoint_for_rank("ipc:///tmp/kv", 1), "ipc:///tmp/kv");
}

#[test]
fn rank_sources_lay_the_ranks_out_like_the_python_relay() {
    assert_eq!(
        rank_sources("tcp://*:5557", Some("tcp://*:5600"), 2),
        vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:5557".to_string(),
                replay_endpoint: Some("tcp://127.0.0.1:5600".to_string()),
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:5558".to_string(),
                replay_endpoint: Some("tcp://127.0.0.1:5601".to_string()),
                topic: None,
            },
        ]
    );
    let lone = rank_sources("tcp://*:6000", Some(""), 0);
    assert_eq!(lone.len(), 1);
    assert_eq!(
        (
            lone[0].rank,
            lone[0].endpoint.as_str(),
            lone[0].replay_endpoint.as_deref()
        ),
        (0, "tcp://127.0.0.1:6000", None)
    );
    let config = RelayConfig::for_publisher("tcp://0.0.0.0:5557", None, "kv", 3);
    assert_eq!(
        config
            .sources
            .iter()
            .map(|source| source.endpoint.as_str())
            .collect::<Vec<_>>(),
        [
            "tcp://127.0.0.1:5557",
            "tcp://127.0.0.1:5558",
            "tcp://127.0.0.1:5559"
        ]
    );
    assert_eq!(config.label(), "tcp://127.0.0.1:5557");
}

#[test]
fn golden_batches_convert_like_the_python_relay() {
    let mut event_id = 0;
    let batch = convert_batch(decode(golden::BATCH1), 9, &mut event_id);
    assert_eq!(event_id, 5);
    assert_eq!(batch.sequence_number, 9);
    assert!((batch.timestamp - 1_700_000_000.5).abs() < f64::EPSILON);
    assert_eq!(batch.dp_rank, None);
    assert_eq!(
        batch
            .events
            .iter()
            .map(|event| event.event_id)
            .collect::<Vec<_>>(),
        vec![1, 2, 4, 5]
    );
    let first = stored(&batch.events[0]);
    assert_eq!(first.parent_block_hash, Some(7));
    assert_eq!(
        first.blocks,
        vec![
            block(i64::MIN, vec![1, 2, 3, 4], None),
            block(-2, vec![5, 6, 7, 8], None),
        ]
    );
    let second = stored(&batch.events[1]);
    assert_eq!(second.parent_block_hash, None);
    assert_eq!(second.blocks, vec![block(0x1234, vec![9, 10], Some(3))]);
    assert_eq!(
        batch.events[2].data,
        Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
            block_hashes: vec![0x1234, -1],
            cache_level: None,
            tier: Some(KvCacheTier::Device as i32),
            medium: Some("GPU".to_string()),
            locality: Some(KvCacheLocality::Local as i32),
            ..Default::default()
        }))
    );
    assert_eq!(
        batch.events[3].data,
        Some(kv_cache_event::Data::Cleared(
            common::KvCacheCleared::default()
        ))
    );

    let batch = convert_batch(decode(golden::BATCH2), 10, &mut event_id);
    assert_eq!(event_id, 6);
    assert_eq!(batch.sequence_number, 10);
    assert_eq!(batch.dp_rank, Some(1));
    assert_eq!(batch.events[0].event_id, 6);
    let only = stored(&batch.events[0]);
    assert_eq!(only.parent_block_hash, Some(41));
    assert_eq!(only.blocks, vec![block(42, vec![100, 101], None)]);
}

#[test]
fn batch_layout_tolerates_an_omitted_rank_and_trailing_fields() {
    let short = rmp_serde::to_vec(&(1.5f64, Vec::<u8>::new())).unwrap();
    let batch = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&short)
        .unwrap()
        .0;
    assert!(batch.events.is_empty());
    assert_eq!(batch.dp_rank, None);

    let long = rmp_serde::to_vec(&(1.5f64, Vec::<u8>::new(), 2i32, "future")).unwrap();
    let batch = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&long)
        .unwrap()
        .0;
    assert_eq!(batch.dp_rank, Some(2));

    let unknown = rmp_serde::to_vec(&serde_json::json!([
        1.5,
        [{"type": "Mystery", "x": 1}, {"type": "AllBlocksCleared"}]
    ]))
    .unwrap();
    let batch = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&unknown)
        .unwrap()
        .0;
    let mut event_id = 4;
    let converted = convert_batch(batch, 7, &mut event_id);
    assert_eq!(event_id, 6, "the skipped event still consumed an id");
    assert_eq!(converted.events.len(), 1);
    assert_eq!(converted.events[0].event_id, 6);
    assert!(matches!(
        converted.events[0].data,
        Some(kv_cache_event::Data::Cleared(_))
    ));
}

#[test]
fn frames_are_split_like_the_python_relay() {
    let payload = golden::bytes(golden::BATCH2);
    let message = RawFrames::Zmq(golden::frame(b"kv", 5, &payload));
    let (sequence, body) = split_frames(&message).expect("three frames");
    assert_eq!(sequence, 5);
    assert_eq!(body, payload.as_slice());

    let mut short = ZmqMessage::from(b"kv".to_vec());
    short.push_back(5u64.to_be_bytes().to_vec().into());
    assert!(split_frames(&RawFrames::Zmq(short)).is_none());

    let mut narrow = ZmqMessage::from(b"kv".to_vec());
    narrow.push_back(vec![1, 2].into());
    narrow.push_back(payload.clone().into());
    assert_eq!(
        split_frames(&RawFrames::Zmq(narrow)).map(|(sequence, _)| sequence),
        Some(0x0102)
    );

    let custom = RawFrames::Custom(vec![
        bytes::Bytes::from_static(b"kv"),
        bytes::Bytes::copy_from_slice(&5u64.to_be_bytes()),
        bytes::Bytes::copy_from_slice(&payload),
    ]);
    assert_eq!(custom.len(), 3);
    assert_eq!(split_frames(&custom), Some((5, payload.as_slice())));
    let short_custom = RawFrames::Custom(vec![
        bytes::Bytes::from_static(b"kv"),
        bytes::Bytes::copy_from_slice(&5u64.to_be_bytes()),
    ]);
    assert_eq!(short_custom.len(), 2);
    assert!(split_frames(&short_custom).is_none());
}

struct Lab {
    publisher: PubSocket,
    router: Option<RouterSocket>,
    relay: Arc<KvEventRelay>,
    prime_payload: Option<Vec<u8>>,
}

async fn start_lab(history_batches: usize, with_replay: bool) -> Lab {
    let mut lab = start_lab_unanswered(history_batches, with_replay).await;
    if with_replay {
        lab.answer_replay(0, &[]).await;
    }
    lab
}

async fn start_lab_unanswered(history_batches: usize, with_replay: bool) -> Lab {
    let mut publisher = PubSocket::new();
    let endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("publisher binds")
        .to_string();
    let (router, replay_endpoint) = if with_replay {
        let mut router = RouterSocket::new();
        let endpoint = router
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("router binds")
            .to_string();
        (Some(router), Some(endpoint))
    } else {
        (None, None)
    };
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint,
            replay_endpoint,
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: DEFAULT_LOAD_TICK,
        heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
    });
    relay.start();
    Lab {
        publisher,
        router,
        relay,
        prime_payload: None,
    }
}

struct StubLoads {
    record: Mutex<common::EngineLoad>,
    asked: AtomicU64,
    progress: AtomicU64,
}

impl StubLoads {
    fn new(running: u32, waiting: u32) -> Arc<Self> {
        Arc::new(Self {
            record: Mutex::new(common::EngineLoad {
                running_requests: running,
                waiting_requests: waiting,
                waiting_uncached_tokens: Some(4_096),
                token_usage: 0.25,
                gen_throughput: 1_200.0,
                max_running_requests: 64,
                cache_hit_rate: Some(0.5),
                num_used_tokens: Some(1_024),
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            }),
            asked: AtomicU64::new(0),
            progress: AtomicU64::new(0),
        })
    }

    fn set(&self, running: u32, waiting: u32) {
        let mut record = self.record.lock().unwrap_or_else(PoisonError::into_inner);
        record.running_requests = running;
        record.waiting_requests = waiting;
    }

    fn set_token_usage(&self, usage: f64) {
        let mut record = self.record.lock().unwrap_or_else(PoisonError::into_inner);
        record.token_usage = usage;
    }

    fn progress(&self) -> u64 {
        self.progress.load(Ordering::Relaxed)
    }
}

impl LoadSource for StubLoads {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        Some(
            self.record
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        )
    }

    fn note_engine_progress(&self) {
        self.progress.fetch_add(1, Ordering::Relaxed);
    }
}

async fn wait_progress(loads: &StubLoads, count: u64) {
    for _ in 0..250 {
        if loads.progress() >= count {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "the load source heard of {} live batches, not {count}",
        loads.progress()
    );
}

async fn start_lab_with_loads(
    loads: Arc<StubLoads>,
    tick: Duration,
    heartbeat: Duration,
    backoff: Duration,
) -> Lab {
    start_lab_with_loads_at(loads, tick, heartbeat, backoff, true).await
}

async fn start_lab_with_loads_at(
    loads: Arc<StubLoads>,
    tick: Duration,
    heartbeat: Duration,
    backoff: Duration,
    prime: bool,
) -> Lab {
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
        history_batches: 100,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: tick,
        heartbeat_interval: heartbeat,
        heartbeat_backoff: backoff,
    });
    relay.set_load_source(loads);
    relay.start();
    let mut lab = Lab {
        publisher,
        router: None,
        relay,
        prime_payload: None,
    };
    if prime {
        lab.prime().await;
    }
    lab
}

fn record_of(batch: &common::KvEventBatch) -> &common::EngineLoad {
    batch.load.as_ref().expect("a load record on the batch")
}

#[tokio::test]
async fn a_subscribers_batches_carry_rate_limited_load_records() {
    let loads = StubLoads::new(3, 1);
    let mut lab = start_lab_with_loads(
        loads,
        Duration::from_secs(10),
        Duration::from_secs(10),
        Duration::from_secs(10),
    )
    .await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;
    let mut stream = lab.subscribe(0).expect("history");
    let first = read(&mut stream).await;
    assert_eq!(first.sequence_number, 0);
    let record = record_of(&first);
    assert_eq!(
        (
            record.running_requests,
            record.waiting_requests,
            record.waiting_uncached_tokens,
            record.sample,
            record.load_only
        ),
        (3, 1, Some(4_096), 1, false)
    );
    assert_eq!(record.cache_hit_rate, Some(0.5));
    assert_eq!(record.max_total_num_tokens, Some(4_096));
    let second = read(&mut stream).await;
    assert_eq!(second.sequence_number, 1);
    if let Some(record) = &second.load {
        assert_eq!((record.running_requests, record.load_only), (3, false));
        assert_eq!(record.cache_hit_rate, None);
        assert_eq!(record.max_total_num_tokens, None);
    }
    lab.publish(2, &batch2).await;
    let live = read_event(&mut stream, "sequence 2").await;
    assert_eq!(live.sequence_number, 2);
    if let Some(record) = &live.load {
        assert_eq!((record.running_requests, record.load_only), (3, false));
        assert_eq!(record.cache_hit_rate, None);
        assert_eq!(record.max_total_num_tokens, None);
    }
    let mut two_rank = start_rank_lab(2, 100).await;
    two_rank.relay.set_load_source(StubLoads::new(2, 0));
    two_rank.prime().await;
    two_rank
        .publish(0, 1, &store_payload(1.0, &[2], Some(1)))
        .await;
    wait_relayed(&two_rank.relay, 3).await;
    let mut ranked = two_rank.subscribe(0).expect("both windows");
    let r0_first = read(&mut ranked).await;
    let r0_second = read(&mut ranked).await;
    let r1_first = read_event(&mut ranked, "rank 1 first batch").await;
    assert_eq!(
        (
            r0_first.dp_rank,
            record_of(&r0_first).max_total_num_tokens,
            r0_second.dp_rank,
            r1_first.dp_rank,
            record_of(&r1_first).max_total_num_tokens,
        ),
        (Some(0), Some(4_096), Some(0), Some(1), Some(4_096))
    );
    if let Some(record) = &r0_second.load {
        assert_eq!(record.running_requests, 2);
        assert_eq!(record.max_total_num_tokens, None);
    }
    let mut rolled = start_lab_with_loads(
        StubLoads::new(1, 0),
        Duration::from_secs(10),
        Duration::from_secs(10),
        Duration::from_secs(10),
    )
    .await;
    rolled.publish(1, &batch2).await;
    wait_relayed(&rolled.relay, 2).await;
    let mut whole = rolled.subscribe(0).expect("history");
    assert_eq!(record_of(&read(&mut whole).await).running_requests, 1);
    let mut plain = start_lab(10, false).await;
    plain.prime().await;
    let mut bare = plain.subscribe(0).expect("history");
    assert!(read(&mut bare).await.load.is_none());
}

#[tokio::test(start_paused = true)]
async fn rank_clock_stamp_gate_enforces_floor_change_and_max_gap() {
    let mut clock = RankClock::new();
    let t0 = tokio::time::Instant::now();
    let r1 = common::EngineLoad {
        running_requests: 3,
        token_usage: 0.801,
        ..Default::default()
    };
    let r2 = common::EngineLoad {
        running_requests: 4,
        token_usage: 0.801,
        ..Default::default()
    };
    let r_below_cutoff = common::EngineLoad {
        running_requests: 3,
        token_usage: 0.799,
        ..Default::default()
    };
    assert_eq!(clock.stamp_gate(t0), StampGate::Always);
    assert!(clock.changed_since_sent(&r1, None));

    clock.sent(&r1, None, t0);
    assert_eq!(clock.stamp_gate(t0), StampGate::Skip);
    assert_eq!(
        clock.stamp_gate(t0 + Duration::from_millis(9)),
        StampGate::Skip
    );
    assert_eq!(
        clock.stamp_gate(t0 + Duration::from_millis(10)),
        StampGate::IfChanged
    );
    assert!(!clock.changed_since_sent(&r1, None));
    assert!(!clock.changed_since_sent(&r_below_cutoff, None));
    assert!(clock.changed_since_sent(&r2, None));
    assert_eq!(
        clock.stamp_gate(t0 + Duration::from_millis(19)),
        StampGate::IfChanged
    );
    assert_eq!(
        clock.stamp_gate(t0 + Duration::from_millis(20)),
        StampGate::Always
    );

    clock.schedule_trailing_refresh(t0 + Duration::from_millis(5));
    assert_eq!(
        clock.trailing_refresh_at(),
        Some(t0 + Duration::from_millis(25))
    );
    clock.schedule_trailing_refresh(t0 + Duration::from_millis(12));
    assert_eq!(
        clock.trailing_refresh_at(),
        Some(t0 + Duration::from_millis(25))
    );
    assert!(!clock.take_trailing_refresh_if_due(t0 + Duration::from_millis(24)));
    assert_eq!(
        clock.trailing_refresh_at(),
        Some(t0 + Duration::from_millis(25))
    );
    assert!(clock.take_trailing_refresh_if_due(t0 + Duration::from_millis(25)));
    assert_eq!(clock.trailing_refresh_at(), None);
    assert!(!clock.take_trailing_refresh_if_due(t0 + Duration::from_millis(25)));

    let interval = Duration::from_millis(100);
    let backoff = Duration::from_millis(300);
    assert!(!clock.due(
        &r_below_cutoff,
        None,
        t0 + Duration::from_millis(25),
        interval,
        backoff
    ));
    clock.schedule_trailing_refresh(t0 + Duration::from_millis(10));
    clock.sent(&r_below_cutoff, None, t0 + Duration::from_millis(20));
    assert_eq!(clock.trailing_refresh_at(), None);

    let t1 = t0 + Duration::from_millis(20);
    assert!(clock.due(&r_below_cutoff, None, t1 + interval, interval, backoff));
    clock.sent(&r_below_cutoff, None, t1 + interval);
    assert!(clock.due(&r_below_cutoff, None, t1 + 2 * interval, interval, backoff));
    clock.sent(&r_below_cutoff, None, t1 + 2 * interval);
    let t_backed = t1 + 2 * interval;
    assert!(!clock.due(
        &r_below_cutoff,
        None,
        t_backed + interval,
        interval,
        backoff
    ));
    clock.published();
    assert_eq!(
        clock.stamp_gate(t_backed + Duration::from_millis(5)),
        StampGate::Skip
    );
    assert!(clock.due(
        &r_below_cutoff,
        None,
        t_backed + interval,
        interval,
        backoff
    ));

    let prefill = common::EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(1_000.0),
        estimated_prefill_token_rate: Some(2_000.0),
        ..Default::default()
    };
    let s0 = t0.into_std();
    clock.sent(&prefill, Some(s0), t_backed + interval);
    assert!(!clock.changed_since_sent(&prefill, Some(s0)));
    assert!(clock.changed_since_sent(&prefill, Some(s0 + Duration::from_millis(1))));

    let zero_rate_prefill = common::EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(1_000.0),
        estimated_prefill_token_rate: Some(0.0),
        ..Default::default()
    };
    clock.sent(&zero_rate_prefill, Some(s0), t_backed + interval);
    assert!(!clock.changed_since_sent(&zero_rate_prefill, Some(s0 + Duration::from_millis(1))));

    let zero_tokens_prefill = common::EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(0.0),
        estimated_prefill_token_rate: Some(2_000.0),
        ..Default::default()
    };
    clock.sent(&zero_tokens_prefill, Some(s0), t_backed + interval);
    assert!(!clock.changed_since_sent(&zero_tokens_prefill, Some(s0 + Duration::from_millis(1))));
}

fn load_slot(source: Option<Arc<dyn LoadSource>>) -> (Arc<LoadSourceSlot>, watch::Receiver<()>) {
    let slot = Arc::new(LoadSourceSlot::new());
    if let Some(source) = source {
        let _ = slot.set(source);
    }
    let installed = slot.subscribe();
    (slot, installed)
}

fn wire_to_batch(wire: WireKvEventBatch) -> common::KvEventBatch {
    match wire {
        WireKvEventBatch::Batch(batch) => batch,
        WireKvEventBatch::PreEncoded {
            prefix,
            load,
            publisher_incarnation,
            replayed,
        } => {
            let mut batch = EncodedBatch::decode_bytes(&prefix).expect("decodes");
            batch.load = load;
            batch.publisher_incarnation = publisher_incarnation;
            batch.replayed = replayed;
            batch
        }
    }
}

async fn next_batch(subscriber: &mut Subscriber) -> common::KvEventBatch {
    wire_to_batch(
        timeout(Duration::from_secs(10), subscriber.next())
            .await
            .expect("subscriber yielded in time")
            .expect("stream open")
            .expect("a batch"),
    )
}

// Its name sorts early: without this guard most stream tests spin and hold every test thread.
#[tokio::test(start_paused = true)]
async fn a_batch_queues_no_refresh_without_a_source_or_for_its_own_rank() {
    let loads = StubLoads::new(3, 1);
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let t0 = tokio::time::Instant::now();
    let (_tx_none, rx_none) = broadcast::channel(16);
    let (none_source, none_installed) = load_slot(None);
    let mut without_source = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx: rx_none,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::from([(Some(0), 1), (Some(1), 1)]),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: none_source,
        source_installed: none_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(100)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    without_source.clocks[0].schedule_trailing_refresh(t0);
    let due_at = without_source.clocks[0].trailing_refresh_at();
    assert!(due_at.is_some());
    tokio::time::advance(Duration::from_millis(25)).await;
    assert!(!without_source.queue_overdue_refreshes(Some(1)).await);
    assert_eq!(without_source.clocks[0].trailing_refresh_at(), due_at);

    let (_tx_some, rx_some) = broadcast::channel(16);
    let (some_source, some_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut with_source = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx: rx_some,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::from([(Some(0), 1), (Some(1), 1)]),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: some_source,
        source_installed: some_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(100)),
        tick_sleep: None,
        due: VecDeque::from([(common::KvEventBatch::default(), None)]),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    with_source.clocks[0].schedule_trailing_refresh(t0);
    assert!(!with_source.queue_overdue_refreshes(Some(0)).await);
    assert_eq!(with_source.due.len(), 1);
    assert_eq!(with_source.clocks[0].trailing_refresh_at(), due_at);

    with_source.clocks[0] = RankClock::new();
    assert!(!with_source.queue_overdue_refreshes(Some(0)).await);
    assert_eq!(with_source.due.len(), 1);

    with_source.clocks[0].schedule_trailing_refresh(tokio::time::Instant::now());
    assert!(!with_source.queue_overdue_refreshes(Some(1)).await);
    assert_eq!(with_source.due.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn subscriber_stamped_rate_limits_and_reused_tick_sleep_fires() {
    let loads = StubLoads::new(3, 1);
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint: "tcp://127.0.0.1:1".to_string(),
            replay_endpoint: None,
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_millis(50),
        heartbeat_interval: Duration::from_millis(200),
        heartbeat_backoff: Duration::from_millis(600),
    });
    let (tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(50),
        heartbeat_interval: Duration::from_millis(200),
        heartbeat_backoff: Duration::from_millis(600),
        clocks: vec![RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(50)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(0),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    send(1);
    let b1 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&b1).sample, 1);
    assert_eq!(record_of(&b1).running_requests, 3);
    assert_eq!(record_of(&b1).max_total_num_tokens, Some(4_096));
    assert_eq!(loads.asked.load(Ordering::Relaxed), 1);
    assert!(subscriber.tick_sleep.is_some());

    tokio::time::advance(Duration::from_millis(5)).await;
    loads.set(9, 4);
    send(2);
    let b2 = next_batch(&mut subscriber).await;
    assert!(b2.load.is_none());
    assert_eq!(loads.asked.load(Ordering::Relaxed), 1);

    tokio::time::advance(Duration::from_millis(5)).await;
    loads.set(3, 1);
    send(3);
    let b3 = next_batch(&mut subscriber).await;
    assert!(b3.load.is_none());
    assert_eq!(loads.asked.load(Ordering::Relaxed), 2);

    tokio::time::advance(Duration::from_millis(2)).await;
    loads.set(9, 4);
    send(4);
    let b4 = next_batch(&mut subscriber).await;
    assert_eq!(b4.sequence_number, 4);
    assert!(!load_only_marker(&b4));
    assert_eq!(
        tokio::time::Instant::now().saturating_duration_since(t0),
        Duration::from_millis(12)
    );
    assert_eq!(record_of(&b4).sample, 2);
    assert_eq!(record_of(&b4).running_requests, 9);
    assert_eq!(record_of(&b4).waiting_requests, 4);
    assert_eq!(record_of(&b4).max_total_num_tokens, None);

    tokio::time::advance(Duration::from_millis(20)).await;
    send(5);
    let b5 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&b5).sample, 3);
    assert_eq!(record_of(&b5).running_requests, 9);
    assert_eq!(record_of(&b5).max_total_num_tokens, None);

    loads.set(12, 0);
    let beat1 = next_batch(&mut subscriber).await;
    let t_beat1 = tokio::time::Instant::now();
    assert!(load_only_marker(&beat1));
    assert_eq!(beat1.sequence_number, 5);
    assert_eq!(record_of(&beat1).sample, 4);
    assert_eq!(record_of(&beat1).running_requests, 12);
    assert_eq!(record_of(&beat1).max_total_num_tokens, Some(4_096));

    let beat2 = next_batch(&mut subscriber).await;
    let t_beat2 = tokio::time::Instant::now();
    assert!(load_only_marker(&beat2));
    assert_eq!(record_of(&beat2).sample, 5);
    assert_eq!(record_of(&beat2).running_requests, 12);
    assert_eq!(
        t_beat2.saturating_duration_since(t_beat1),
        Duration::from_millis(200)
    );
    assert!(subscriber.tick_sleep.is_some());

    tokio::time::advance(Duration::from_millis(105)).await;
    send(6);
    let b6 = next_batch(&mut subscriber).await;
    assert_eq!(b6.sequence_number, 6);
    assert!(!load_only_marker(&b6));
    assert_eq!(record_of(&b6).sample, 6);
    assert_eq!(record_of(&b6).max_total_num_tokens, None);

    tokio::time::advance(Duration::from_millis(105)).await;
    send(7);
    let b7 = next_batch(&mut subscriber).await;
    assert_eq!(b7.sequence_number, 7);
    assert!(!load_only_marker(&b7));
    assert_eq!(record_of(&b7).sample, 7);
    assert_eq!(record_of(&b7).max_total_num_tokens, Some(4_096));
}

#[tokio::test(start_paused = true)]
async fn suppressed_final_batch_schedules_trailing_refresh_cancelled_by_newer_stamp() {
    let loads = StubLoads::new(3, 1);
    loads.set_token_usage(0.801);
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint: "tcp://127.0.0.1:1".to_string(),
            replay_endpoint: None,
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let (tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(100)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(0),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    // Steady 12 ms batches stamp on event batches without racing a trailing refresh.
    send(1);
    let b1 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&b1).token_usage, 0.801);
    assert_eq!(record_of(&b1).max_total_num_tokens, Some(4_096));
    tokio::time::advance(Duration::from_millis(12)).await;
    loads.set_token_usage(0.799);
    send(2);
    let b2 = next_batch(&mut subscriber).await;
    assert!(b2.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(32))
    );
    tokio::time::advance(Duration::from_millis(12)).await;
    send(3);
    let b3 = next_batch(&mut subscriber).await;
    assert_eq!(b3.sequence_number, 3);
    assert!(!load_only_marker(&b3));
    assert_eq!(record_of(&b3).sample, 2);
    assert_eq!(record_of(&b3).token_usage, 0.799);
    assert_eq!(record_of(&b3).max_total_num_tokens, None);
    assert_eq!(subscriber.clocks[0].trailing_refresh_at(), None);

    // Final batch suppressed at +12 ms fires a core-only trailing refresh 20 ms later.
    tokio::time::advance(Duration::from_millis(12)).await;
    loads.set_token_usage(0.801);
    send(4);
    let b4 = next_batch(&mut subscriber).await;
    assert!(b4.load.is_none());
    let trailing = next_batch(&mut subscriber).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(56));
    assert!(load_only_marker(&trailing));
    assert_eq!(trailing.sequence_number, 4);
    assert_eq!(record_of(&trailing).sample, 3);
    assert_eq!(record_of(&trailing).token_usage, 0.801);
    assert_eq!(record_of(&trailing).max_total_num_tokens, None);

    // Final batch skipped in < 10 ms floor ships 20 ms after suppression without re-arming.
    tokio::time::advance(Duration::from_millis(5)).await;
    loads.set(7, 2);
    send(5);
    let b5 = next_batch(&mut subscriber).await;
    assert!(b5.load.is_none());
    tokio::time::advance(Duration::from_millis(3)).await;
    send(6);
    let b6 = next_batch(&mut subscriber).await;
    assert!(b6.load.is_none());
    let trailing2 = next_batch(&mut subscriber).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(81));
    assert!(load_only_marker(&trailing2));
    assert_eq!(trailing2.sequence_number, 6);
    assert_eq!(record_of(&trailing2).running_requests, 7);
    assert_eq!(record_of(&trailing2).waiting_requests, 2);
    assert_eq!(record_of(&trailing2).max_total_num_tokens, None);

    // Newer stamped batch cancels pending trailing refresh; idle heartbeat follows at >= 1 s.
    tokio::time::advance(Duration::from_millis(5)).await;
    send(7);
    let b7 = next_batch(&mut subscriber).await;
    assert!(b7.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(106))
    );
    tokio::time::advance(Duration::from_millis(7)).await;
    loads.set(11, 3);
    send(8);
    let b8 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&b8).running_requests, 11);
    assert_eq!(subscriber.clocks[0].trailing_refresh_at(), None);

    // A trailing refresh coinciding with `load_tick` still follows `last_telemetry_at`.
    loads.set(12, 0);
    let tick_change = next_batch(&mut subscriber).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(100));
    assert!(load_only_marker(&tick_change));
    assert_eq!(record_of(&tick_change).max_total_num_tokens, Some(4_096));

    tokio::time::advance(Duration::from_millis(75)).await;
    send(9);
    let b9 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&b9).running_requests, 12);
    tokio::time::advance(Duration::from_millis(5)).await;
    loads.set(14, 0);
    send(10);
    let b10 = next_batch(&mut subscriber).await;
    assert!(b10.load.is_none());
    let tick_trailing = next_batch(&mut subscriber).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(200));
    assert!(load_only_marker(&tick_trailing));
    assert_eq!(tick_trailing.sequence_number, 10);
    assert_eq!(record_of(&tick_trailing).running_requests, 14);
    assert_eq!(record_of(&tick_trailing).max_total_num_tokens, None);

    let heartbeat = next_batch(&mut subscriber).await;
    assert!(load_only_marker(&heartbeat));
    assert_eq!(record_of(&heartbeat).max_total_num_tokens, Some(4_096));
    assert_eq!(
        tokio::time::Instant::now(),
        t0 + Duration::from_millis(1_200)
    );
}

#[tokio::test(start_paused = true)]
async fn slow_if_changed_read_crossing_max_gap_stamps_instead_of_suppressing() {
    struct SlowClockLoad {
        usage: Mutex<f64>,
        delay_until: Mutex<Option<tokio::time::Instant>>,
    }

    impl LoadSource for SlowClockLoad {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let usage = *self.usage.lock().unwrap_or_else(PoisonError::into_inner);
            Some(common::EngineLoad {
                running_requests: 3,
                waiting_requests: 1,
                token_usage: usage,
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            })
        }

        fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
            if let Some(target) = self
                .delay_until
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                tokio::time::resume();
                while tokio::time::Instant::now() < target {
                    std::thread::sleep(Duration::from_millis(1));
                }
                tokio::time::pause();
            }
            self.load(dp_rank).map(|record| LoadSample {
                record,
                sampled_at: None,
                measured_at: Some(tokio::time::Instant::now()),
            })
        }
    }

    let loads = Arc::new(SlowClockLoad {
        usage: Mutex::new(0.801),
        delay_until: Mutex::new(None),
    });
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint: "tcp://127.0.0.1:1".to_string(),
            replay_endpoint: None,
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(2),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let (tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(2),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_secs(1)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(0),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    send(1);
    let b1 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&b1).sample, 1);
    assert_eq!(record_of(&b1).token_usage, 0.801);

    tokio::time::advance(Duration::from_millis(1)).await;
    send(2);
    let b2 = next_batch(&mut subscriber).await;
    assert!(b2.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(21))
    );

    tokio::time::advance(Duration::from_millis(18)).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(19));
    *loads.usage.lock().unwrap_or_else(PoisonError::into_inner) = 0.799;
    *loads
        .delay_until
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(t0 + Duration::from_millis(23));
    send(3);
    let b3 = next_batch(&mut subscriber).await;
    assert!(tokio::time::Instant::now() >= t0 + Duration::from_millis(23));
    assert!(!load_only_marker(&b3));
    assert_eq!(record_of(&b3).sample, 2);
    assert_eq!(record_of(&b3).token_usage, 0.799);
    assert_eq!(subscriber.clocks[0].trailing_refresh_at(), None);

    tokio::time::advance(Duration::from_millis(19)).await;
    *loads.usage.lock().unwrap_or_else(PoisonError::into_inner) = 0.801;
    send(4);
    let b4 = next_batch(&mut subscriber).await;
    assert!(b4.load.is_none());
    assert!(subscriber.clocks[0].trailing_refresh_at().is_some());
}

#[tokio::test(start_paused = true)]
async fn overdue_trailing_refresh_runs_before_routine_tick_heartbeat_on_late_wake() {
    let loads = StubLoads::new(3, 1);
    loads.set_token_usage(0.801);
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let (tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_secs(1)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |rank: i32, seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    send(0, 1);
    let r0_1 = next_batch(&mut subscriber).await;
    assert_eq!((r0_1.dp_rank, r0_1.sequence_number), (Some(0), 1));
    assert_eq!(record_of(&r0_1).token_usage, 0.801);

    tokio::time::advance(Duration::from_millis(970)).await;
    send(1, 10);
    let r1_10 = next_batch(&mut subscriber).await;
    assert_eq!((r1_10.dp_rank, r1_10.sequence_number), (Some(1), 10));
    assert_eq!(record_of(&r1_10).token_usage, 0.801);

    tokio::time::advance(Duration::from_millis(5)).await;
    loads.set_token_usage(0.799);
    send(1, 11);
    let r1_11 = next_batch(&mut subscriber).await;
    assert_eq!((r1_11.dp_rank, r1_11.sequence_number), (Some(1), 11));
    assert!(r1_11.load.is_none());
    assert_eq!(
        subscriber.clocks[1].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(995))
    );
    assert_eq!(
        subscriber.next_tick,
        Some(t0 + Duration::from_millis(1_000))
    );

    tokio::time::advance(Duration::from_millis(30)).await;
    assert_eq!(
        tokio::time::Instant::now(),
        t0 + Duration::from_millis(1_005)
    );

    let reads_before = loads.asked.load(Ordering::Relaxed);
    let first = next_batch(&mut subscriber).await;
    assert_eq!(
        loads.asked.load(Ordering::Relaxed) - reads_before,
        2,
        "coincident trailing refresh and routine tick must sample each rank once"
    );
    assert_eq!(
        tokio::time::Instant::now(),
        t0 + Duration::from_millis(1_005)
    );
    assert!(load_only_marker(&first));
    assert_eq!((first.dp_rank, first.sequence_number), (Some(1), 11));
    assert_eq!(record_of(&first).token_usage, 0.799);
    assert_eq!(record_of(&first).max_total_num_tokens, None);
    assert_eq!(subscriber.clocks[1].trailing_refresh_at(), None);
    assert_eq!(
        subscriber.next_tick,
        Some(t0 + Duration::from_millis(2_005))
    );
    assert_eq!(subscriber.due.len(), 1);

    let second = next_batch(&mut subscriber).await;
    assert_eq!(
        tokio::time::Instant::now(),
        t0 + Duration::from_millis(1_005)
    );
    assert!(load_only_marker(&second));
    assert_eq!((second.dp_rank, second.sequence_number), (Some(0), 1));
    assert_eq!(record_of(&second).max_total_num_tokens, Some(4_096));
    assert_eq!(
        subscriber.next_tick,
        Some(t0 + Duration::from_millis(2_005))
    );
    assert!(subscriber.due.is_empty());
}

#[tokio::test(start_paused = true)]
async fn coincident_trailing_refresh_and_tick_do_not_duplicate_rank_on_concurrent_change() {
    struct ChangingLoads {
        reads: [AtomicU64; 2],
    }

    impl LoadSource for ChangingLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let slot = usize::try_from(dp_rank?).ok()?;
            let n = self.reads.get(slot)?.fetch_add(1, Ordering::Relaxed) + 1;
            Some(common::EngineLoad {
                running_requests: u32::try_from(n).ok()?,
                token_usage: 0.5,
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            })
        }
    }

    let loads = Arc::new(ChangingLoads {
        reads: [AtomicU64::new(0), AtomicU64::new(0)],
    });
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let (tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_secs(1)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |rank: i32, seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    send(0, 1);
    let _ = next_batch(&mut subscriber).await;
    tokio::time::advance(Duration::from_millis(970)).await;
    send(1, 10);
    let _ = next_batch(&mut subscriber).await;
    tokio::time::advance(Duration::from_millis(5)).await;
    send(1, 11);
    let suppressed = next_batch(&mut subscriber).await;
    assert!(suppressed.load.is_none());

    tokio::time::advance(Duration::from_millis(30)).await;
    let r0_before = loads.reads[0].load(Ordering::Relaxed);
    let r1_before = loads.reads[1].load(Ordering::Relaxed);

    let first = next_batch(&mut subscriber).await;
    assert_eq!(loads.reads[0].load(Ordering::Relaxed) - r0_before, 1);
    assert_eq!(loads.reads[1].load(Ordering::Relaxed) - r1_before, 1);
    assert_eq!((first.dp_rank, first.sequence_number), (Some(1), 11));
    assert!(load_only_marker(&first));
    assert_eq!(subscriber.due.len(), 1);

    let second = next_batch(&mut subscriber).await;
    assert_eq!((second.dp_rank, second.sequence_number), (Some(0), 1));
    assert!(load_only_marker(&second));
    assert!(subscriber.due.is_empty());
}

#[tokio::test(start_paused = true)]
async fn busy_rank_trailing_refreshes_cannot_starve_overdue_routine_load_tick() {
    struct PerRankLoads {
        running: [AtomicU64; 2],
    }

    impl LoadSource for PerRankLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let slot = usize::try_from(dp_rank?).ok()?;
            let running = u32::try_from(self.running.get(slot)?.load(Ordering::Relaxed)).ok()?;
            Some(common::EngineLoad {
                running_requests: running,
                waiting_requests: 0,
                token_usage: 0.25,
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            })
        }
    }

    let loads = Arc::new(PerRankLoads {
        running: [AtomicU64::new(3), AtomicU64::new(1)],
    });
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_millis(200),
        heartbeat_backoff: Duration::from_millis(600),
    });
    let (tx, rx) = broadcast::channel(64);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_millis(200),
        heartbeat_backoff: Duration::from_millis(600),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(100)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |rank: i32, seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    send(0, 1);
    let r0_1 = next_batch(&mut subscriber).await;
    assert_eq!((r0_1.dp_rank, r0_1.sequence_number), (Some(0), 1));
    assert_eq!(record_of(&r0_1).running_requests, 3);

    send(1, 1);
    let r1_1 = next_batch(&mut subscriber).await;
    assert_eq!((r1_1.dp_rank, r1_1.sequence_number), (Some(1), 1));
    assert_eq!(record_of(&r1_1).running_requests, 1);

    tokio::time::advance(Duration::from_millis(80)).await;
    send(0, 2);
    let r0_2 = next_batch(&mut subscriber).await;
    assert_eq!((r0_2.dp_rank, r0_2.sequence_number), (Some(0), 2));
    assert!(r0_2.load.is_some());

    tokio::time::advance(Duration::from_millis(5)).await;
    loads.running[0].store(4, Ordering::Relaxed);
    loads.running[1].store(9, Ordering::Relaxed);
    send(0, 3);
    let r0_3 = next_batch(&mut subscriber).await;
    assert_eq!((r0_3.dp_rank, r0_3.sequence_number), (Some(0), 3));
    assert!(r0_3.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(105))
    );

    send(0, 4);
    tokio::time::advance(Duration::from_millis(25)).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(110));

    let first = next_batch(&mut subscriber).await;
    assert!(load_only_marker(&first));
    assert_eq!((first.dp_rank, first.sequence_number), (Some(0), 3));
    assert_eq!(record_of(&first).running_requests, 4);
    assert_eq!(record_of(&first).max_total_num_tokens, None);
    assert_eq!(subscriber.next_tick, Some(t0 + Duration::from_millis(210)));
    assert!(subscriber.prefer_live);
    assert_eq!(subscriber.due.len(), 1);

    let second = next_batch(&mut subscriber).await;
    assert!(load_only_marker(&second));
    assert_eq!((second.dp_rank, second.sequence_number), (Some(1), 1));
    assert_eq!(record_of(&second).running_requests, 9);
    assert_eq!(record_of(&second).max_total_num_tokens, Some(4_096));
    assert_eq!(subscriber.next_tick, Some(t0 + Duration::from_millis(210)));
    assert!(subscriber.prefer_live);

    let r0_4 = next_batch(&mut subscriber).await;
    assert!(!load_only_marker(&r0_4));
    assert_eq!((r0_4.dp_rank, r0_4.sequence_number), (Some(0), 4));
    assert!(r0_4.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(130))
    );

    let mut rank1_heartbeats = 0usize;
    let mut seq0 = 4u64;
    for _ in 0..12 {
        seq0 += 1;
        send(0, seq0);
        tokio::time::advance(Duration::from_millis(25)).await;
        let mut saw_live = false;
        for _ in 0..3 {
            let batch = next_batch(&mut subscriber).await;
            if batch.dp_rank == Some(1) {
                assert!(load_only_marker(&batch));
                assert_eq!(batch.sequence_number, 1);
                assert_eq!(record_of(&batch).running_requests, 9);
                assert_eq!(record_of(&batch).max_total_num_tokens, Some(4_096));
                rank1_heartbeats += 1;
            } else if !load_only_marker(&batch) {
                assert_eq!((batch.dp_rank, batch.sequence_number), (Some(0), seq0));
                assert!(batch.load.is_none());
                saw_live = true;
                break;
            }
        }
        assert!(saw_live);
    }
    assert!(rank1_heartbeats >= 1);
}

#[tokio::test(start_paused = true)]
async fn unavailable_load_sample_retries_trailing_refresh_without_spinning() {
    struct ToggleRankLoads {
        available: [AtomicBool; 2],
        running: [AtomicU64; 2],
        polls: [AtomicU64; 2],
    }

    impl LoadSource for ToggleRankLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let slot = usize::try_from(dp_rank?).ok()?;
            self.polls.get(slot)?.fetch_add(1, Ordering::Relaxed);
            if !self.available.get(slot)?.load(Ordering::Relaxed) {
                return None;
            }
            let running = u32::try_from(self.running.get(slot)?.load(Ordering::Relaxed)).ok()?;
            Some(common::EngineLoad {
                running_requests: running,
                waiting_requests: 0,
                token_usage: 0.25,
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            })
        }
    }

    let loads = Arc::new(ToggleRankLoads {
        available: [AtomicBool::new(true), AtomicBool::new(true)],
        running: [AtomicU64::new(3), AtomicU64::new(1)],
        polls: [AtomicU64::new(0), AtomicU64::new(0)],
    });
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(2),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let (tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(2),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_secs(1)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |rank: i32, seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    send(0, 1);
    let r0_1 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&r0_1).running_requests, 3);

    send(1, 1);
    let r1_1 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&r1_1).running_requests, 1);

    tokio::time::advance(Duration::from_millis(5)).await;
    loads.running[0].store(7, Ordering::Relaxed);
    loads.available[0].store(false, Ordering::Relaxed);
    send(0, 2);
    let r0_2 = next_batch(&mut subscriber).await;
    assert_eq!((r0_2.dp_rank, r0_2.sequence_number), (Some(0), 2));
    assert!(r0_2.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(25))
    );

    tokio::time::advance(Duration::from_millis(20)).await;
    let polls_before = loads.polls[0].load(Ordering::Relaxed);
    assert!(timeout(Duration::from_millis(15), subscriber.next())
        .await
        .is_err());
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(40));
    assert_eq!(loads.polls[0].load(Ordering::Relaxed) - polls_before, 1);
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(45))
    );
    assert_eq!(subscriber.next_tick, Some(t0 + Duration::from_secs(1)));

    loads.available[0].store(true, Ordering::Relaxed);
    let refresh = next_batch(&mut subscriber).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(45));
    assert!(load_only_marker(&refresh));
    assert_eq!((refresh.dp_rank, refresh.sequence_number), (Some(0), 2));
    assert_eq!(record_of(&refresh).running_requests, 7);
    assert_eq!(record_of(&refresh).max_total_num_tokens, None);
    assert_eq!(subscriber.clocks[0].trailing_refresh_at(), None);

    loads.available[1].store(false, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(955)).await;
    subscriber.queue_due_records(tokio::time::Instant::now(), true, None, &[], None);
    assert_eq!(subscriber.clocks[1].trailing_refresh_at(), None);
}

#[tokio::test(start_paused = true)]
async fn overdue_trailing_refresh_preempts_another_ranks_replay_and_snapshot() {
    let loads = StubLoads::new(3, 1);
    loads.set_token_usage(0.799);
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let encoded = |rank: i32, seq: u64| {
        EncodedBatch::new(&common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        })
    };
    let (_tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (replay_source, replay_installed) =
        load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut replay_sub = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::from([
            encoded(0, 1),
            encoded(0, 2),
            encoded(1, 10),
            encoded(1, 11),
            encoded(1, 12),
        ]),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: replay_source,
        source_installed: replay_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(100)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };

    let r0_1 = next_batch(&mut replay_sub).await;
    assert_eq!((r0_1.dp_rank, r0_1.sequence_number), (Some(0), 1));
    assert_eq!(record_of(&r0_1).token_usage, 0.799);

    tokio::time::advance(Duration::from_millis(5)).await;
    loads.set_token_usage(0.801);
    let r0_2 = next_batch(&mut replay_sub).await;
    assert_eq!((r0_2.dp_rank, r0_2.sequence_number), (Some(0), 2));
    assert!(r0_2.load.is_none());

    tokio::time::advance(Duration::from_millis(11)).await;
    let r1_10 = next_batch(&mut replay_sub).await;
    assert_eq!((r1_10.dp_rank, r1_10.sequence_number), (Some(1), 10));
    assert!(!load_only_marker(&r1_10));

    tokio::time::advance(Duration::from_millis(9)).await;
    let r0_refresh = next_batch(&mut replay_sub).await;
    assert!(load_only_marker(&r0_refresh));
    assert_eq!(
        (r0_refresh.dp_rank, r0_refresh.sequence_number),
        (Some(0), 2)
    );
    assert_eq!(record_of(&r0_refresh).token_usage, 0.801);
    assert_eq!(record_of(&r0_refresh).max_total_num_tokens, None);

    let r1_11 = next_batch(&mut replay_sub).await;
    let r1_12 = next_batch(&mut replay_sub).await;
    assert_eq!((r1_11.dp_rank, r1_11.sequence_number), (Some(1), 11));
    assert!(r1_11.load.is_none());
    assert_eq!((r1_12.dp_rank, r1_12.sequence_number), (Some(1), 12));

    let mut state = LiveState::new();
    let block_count = CHUNK_BLOCKS as i64 + 1;
    for rank in [0, 1] {
        state.apply(&common::KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(rank),
            events: vec![common::KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                    blocks: (1..=block_count)
                        .map(|block_hash| common::KvBlock {
                            block_hash,
                            block_size: 16,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                })),
            }],
            ..Default::default()
        });
    }
    let cuts = BTreeMap::from([
        (
            Some(0),
            RankCut {
                through: 100,
                unknown_before: 0,
            },
        ),
        (
            Some(1),
            RankCut {
                through: 50,
                unknown_before: 0,
            },
        ),
    ]);
    let chunks = Arc::new(SnapshotChunks::new(state.snapshot(), &cuts, 1.0));
    assert_eq!(chunks.chunk_count(), 4);
    let (_done, built) = watch::channel(Some(Ok(chunks)));
    let build = Arc::new(SnapshotBuild {
        cuts,
        generation: 0,
        timestamp: 1.0,
        built,
    });
    loads.set_token_usage(0.799);
    let (_tx2, rx2) = broadcast::channel(16);
    let t_snap = tokio::time::Instant::now();
    let (snap_source, snap_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut snap_sub = Subscriber {
        snapshot: SnapshotPhase::Building(build),
        replay: VecDeque::from([encoded(1, 51)]),
        refilled: false,
        pending_live: None,
        rx: rx2,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: snap_source,
        source_installed: snap_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t_snap,
        next_tick: Some(t_snap + Duration::from_millis(100)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };

    let c0 = next_batch(&mut snap_sub).await;
    assert_eq!((c0.dp_rank, c0.sequence_number), (Some(0), 99));
    assert_eq!(snap_sub.sent.get(&Some(0)), Some(&99));
    assert_eq!(snap_sub.sent.get(&Some(1)), None);
    assert_eq!(record_of(&c0).token_usage, 0.799);

    tokio::time::advance(Duration::from_millis(5)).await;
    loads.set_token_usage(0.801);
    let c1 = next_batch(&mut snap_sub).await;
    assert_eq!((c1.dp_rank, c1.sequence_number), (Some(0), 100));
    assert!(c1.load.is_none());

    tokio::time::advance(Duration::from_millis(11)).await;
    let c2 = next_batch(&mut snap_sub).await;
    assert_eq!((c2.dp_rank, c2.sequence_number), (Some(1), 49));
    assert!(!load_only_marker(&c2));

    tokio::time::advance(Duration::from_millis(9)).await;
    let snap_refresh = next_batch(&mut snap_sub).await;
    assert!(load_only_marker(&snap_refresh));
    assert_eq!(
        (snap_refresh.dp_rank, snap_refresh.sequence_number),
        (Some(0), 100)
    );
    assert_eq!(record_of(&snap_refresh).token_usage, 0.801);
    assert_eq!(record_of(&snap_refresh).max_total_num_tokens, None);

    let c3 = next_batch(&mut snap_sub).await;
    assert_eq!((c3.dp_rank, c3.sequence_number), (Some(1), 50));
    assert!(c3.load.is_none());
    let after_snap = next_batch(&mut snap_sub).await;
    assert_eq!(
        (after_snap.dp_rank, after_snap.sequence_number),
        (Some(1), 51)
    );
    assert_eq!(snap_sub.sent.get(&Some(0)), Some(&100));
    assert_eq!(snap_sub.sent.get(&Some(1)), Some(&51));
}

#[tokio::test(start_paused = true)]
async fn overdue_trailing_refresh_preempts_another_ranks_live_batch_under_backpressure() {
    let loads = StubLoads::new(3, 1);
    loads.set_token_usage(0.799);
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(10),
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_backoff: Duration::from_secs(120),
    });
    let (tx, rx) = broadcast::channel(64);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(10),
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_backoff: Duration::from_secs(120),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_secs(10)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |rank: i32, seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    let mut seq0 = 0u64;
    let mut seq1 = 0u64;
    for _ in 0..32 {
        loads.set_token_usage(0.799);
        seq0 += 1;
        send(0, seq0);
        let stamped = next_batch(&mut subscriber).await;
        assert_eq!((stamped.dp_rank, stamped.sequence_number), (Some(0), seq0));
        assert_eq!(record_of(&stamped).token_usage, 0.799);

        tokio::time::advance(Duration::from_millis(5)).await;
        loads.set_token_usage(0.801);
        seq0 += 1;
        send(0, seq0);
        let suppressed = next_batch(&mut subscriber).await;
        assert_eq!(
            (suppressed.dp_rank, suppressed.sequence_number),
            (Some(0), seq0)
        );
        assert!(suppressed.load.is_none());

        tokio::time::advance(Duration::from_millis(25)).await;
        seq1 += 1;
        send(1, seq1);
        seq1 += 1;
        send(1, seq1);

        let refresh = next_batch(&mut subscriber).await;
        assert!(load_only_marker(&refresh));
        assert_eq!((refresh.dp_rank, refresh.sequence_number), (Some(0), seq0));
        assert_eq!(record_of(&refresh).token_usage, 0.801);
        assert_eq!(record_of(&refresh).max_total_num_tokens, None);
        assert_eq!(subscriber.clocks[0].trailing_refresh_at(), None);

        let r1_a = next_batch(&mut subscriber).await;
        assert!(!load_only_marker(&r1_a));
        assert_eq!((r1_a.dp_rank, r1_a.sequence_number), (Some(1), seq1 - 1));
        assert!(r1_a.load.is_some());

        let r1_b = next_batch(&mut subscriber).await;
        assert!(!load_only_marker(&r1_b));
        assert_eq!((r1_b.dp_rank, r1_b.sequence_number), (Some(1), seq1));
        assert!(r1_b.load.is_none());
        assert!(subscriber.pending_live.is_none());

        tokio::time::advance(Duration::from_millis(20)).await;
        let r1_refresh = next_batch(&mut subscriber).await;
        assert!(load_only_marker(&r1_refresh));
        assert_eq!(
            (r1_refresh.dp_rank, r1_refresh.sequence_number),
            (Some(1), seq1)
        );
    }
}

#[tokio::test(start_paused = true)]
async fn slow_load_read_defers_batch_for_another_ranks_overdue_refresh() {
    struct SlowRank1Load {
        rank0_usage: Mutex<f64>,
        rank1_delay_until: Mutex<Option<tokio::time::Instant>>,
    }

    impl LoadSource for SlowRank1Load {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let token_usage = match dp_rank? {
                0 => *self
                    .rank0_usage
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
                _ => 0.400,
            };
            Some(common::EngineLoad {
                running_requests: 3,
                waiting_requests: 1,
                token_usage,
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            })
        }

        fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
            if dp_rank == Some(1) {
                if let Some(target) = self
                    .rank1_delay_until
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take()
                {
                    tokio::time::resume();
                    while tokio::time::Instant::now() < target {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    tokio::time::pause();
                }
            }
            self.load(dp_rank).map(|record| LoadSample {
                record,
                sampled_at: None,
                measured_at: Some(tokio::time::Instant::now()),
            })
        }
    }

    let loads = Arc::new(SlowRank1Load {
        rank0_usage: Mutex::new(0.799),
        rank1_delay_until: Mutex::new(None),
    });
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(10),
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_backoff: Duration::from_secs(120),
    });
    let (tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(10),
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_backoff: Duration::from_secs(120),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_secs(10)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |rank: i32, seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };
    let encoded = |rank: i32, seq: u64| {
        EncodedBatch::new(&common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        })
    };

    send(0, 1);
    let r0_1 = next_batch(&mut subscriber).await;
    assert_eq!((r0_1.dp_rank, r0_1.sequence_number), (Some(0), 1));
    assert_eq!(record_of(&r0_1).sample, 1);
    assert_eq!(record_of(&r0_1).token_usage, 0.799);

    tokio::time::advance(Duration::from_millis(1)).await;
    *loads
        .rank0_usage
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = 0.801;
    send(0, 2);
    let r0_2 = next_batch(&mut subscriber).await;
    assert_eq!((r0_2.dp_rank, r0_2.sequence_number), (Some(0), 2));
    assert!(r0_2.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t0 + Duration::from_millis(21))
    );

    tokio::time::advance(Duration::from_millis(18)).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(19));
    *loads
        .rank1_delay_until
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(t0 + Duration::from_millis(23));
    send(1, 10);

    let refresh = next_batch(&mut subscriber).await;
    assert!(tokio::time::Instant::now() >= t0 + Duration::from_millis(23));
    assert!(load_only_marker(&refresh));
    assert_eq!((refresh.dp_rank, refresh.sequence_number), (Some(0), 2));
    assert_eq!(record_of(&refresh).sample, 2);
    assert_eq!(record_of(&refresh).token_usage, 0.801);
    assert_eq!(subscriber.clocks[0].trailing_refresh_at(), None);
    assert_eq!(subscriber.sent.get(&Some(1)), None);
    assert!(subscriber.pending_live.is_some());

    let r1_10 = next_batch(&mut subscriber).await;
    assert!(!load_only_marker(&r1_10));
    assert_eq!((r1_10.dp_rank, r1_10.sequence_number), (Some(1), 10));
    assert_eq!(record_of(&r1_10).sample, 3);
    assert_eq!(record_of(&r1_10).token_usage, 0.400);
    assert_eq!(subscriber.sent.get(&Some(1)), Some(&10));
    assert!(subscriber.pending_live.is_none());

    tokio::time::advance(Duration::from_millis(25)).await;
    let t1 = tokio::time::Instant::now();
    *loads
        .rank0_usage
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = 0.799;
    subscriber.replay.push_back(encoded(0, 3));
    let r0_3 = next_batch(&mut subscriber).await;
    assert_eq!((r0_3.dp_rank, r0_3.sequence_number), (Some(0), 3));
    assert_eq!(record_of(&r0_3).sample, 4);

    tokio::time::advance(Duration::from_millis(1)).await;
    *loads
        .rank0_usage
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = 0.802;
    subscriber.replay.push_back(encoded(0, 4));
    let r0_4 = next_batch(&mut subscriber).await;
    assert!(r0_4.load.is_none());
    assert_eq!(
        subscriber.clocks[0].trailing_refresh_at(),
        Some(t1 + Duration::from_millis(21))
    );

    tokio::time::advance(Duration::from_millis(18)).await;
    assert_eq!(tokio::time::Instant::now(), t1 + Duration::from_millis(19));
    *loads
        .rank1_delay_until
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(t1 + Duration::from_millis(23));
    subscriber.replay.push_back(encoded(1, 11));

    let replay_refresh = next_batch(&mut subscriber).await;
    assert!(tokio::time::Instant::now() >= t1 + Duration::from_millis(23));
    assert!(load_only_marker(&replay_refresh));
    assert_eq!(
        (replay_refresh.dp_rank, replay_refresh.sequence_number),
        (Some(0), 4)
    );
    assert_eq!(record_of(&replay_refresh).sample, 5);
    assert_eq!(record_of(&replay_refresh).token_usage, 0.802);
    assert_eq!(subscriber.sent.get(&Some(1)), Some(&10));
    assert_eq!(subscriber.replay.len(), 1);

    let r1_11 = next_batch(&mut subscriber).await;
    assert!(!load_only_marker(&r1_11));
    assert_eq!((r1_11.dp_rank, r1_11.sequence_number), (Some(1), 11));
    assert_eq!(record_of(&r1_11).sample, 6);
    assert_eq!(subscriber.sent.get(&Some(1)), Some(&11));
    assert!(subscriber.replay.is_empty());

    let mut state = LiveState::new();
    let block_count = CHUNK_BLOCKS as i64 + 1;
    for rank in [0, 1] {
        state.apply(&common::KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(rank),
            events: vec![common::KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                    blocks: (1..=block_count)
                        .map(|block_hash| common::KvBlock {
                            block_hash,
                            block_size: 16,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                })),
            }],
            ..Default::default()
        });
    }
    let cuts = BTreeMap::from([
        (
            Some(0),
            RankCut {
                through: 100,
                unknown_before: 0,
            },
        ),
        (
            Some(1),
            RankCut {
                through: 50,
                unknown_before: 0,
            },
        ),
    ]);
    let chunks = Arc::new(SnapshotChunks::new(state.snapshot(), &cuts, 1.0));
    let (_done, built) = watch::channel(Some(Ok(chunks)));
    let build = Arc::new(SnapshotBuild {
        cuts,
        generation: 0,
        timestamp: 1.0,
        built,
    });
    *loads
        .rank0_usage
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = 0.799;
    let (_tx_snap, rx_snap) = broadcast::channel(16);
    let t_snap = tokio::time::Instant::now();
    let (snap_source, snap_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut snap_sub = Subscriber {
        snapshot: SnapshotPhase::Building(build),
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx: rx_snap,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: snap_source,
        source_installed: snap_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(10),
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_backoff: Duration::from_secs(120),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t_snap,
        next_tick: Some(t_snap + Duration::from_secs(10)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };

    let c0 = next_batch(&mut snap_sub).await;
    assert_eq!((c0.dp_rank, c0.sequence_number), (Some(0), 99));
    assert_eq!(record_of(&c0).sample, 1);

    tokio::time::advance(Duration::from_millis(1)).await;
    *loads
        .rank0_usage
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = 0.803;
    let c1 = next_batch(&mut snap_sub).await;
    assert_eq!((c1.dp_rank, c1.sequence_number), (Some(0), 100));
    assert!(c1.load.is_none());
    assert_eq!(
        snap_sub.clocks[0].trailing_refresh_at(),
        Some(t_snap + Duration::from_millis(21))
    );

    tokio::time::advance(Duration::from_millis(18)).await;
    assert_eq!(
        tokio::time::Instant::now(),
        t_snap + Duration::from_millis(19)
    );
    *loads
        .rank1_delay_until
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(t_snap + Duration::from_millis(23));

    let snap_refresh = next_batch(&mut snap_sub).await;
    assert!(tokio::time::Instant::now() >= t_snap + Duration::from_millis(23));
    assert!(load_only_marker(&snap_refresh));
    assert_eq!(
        (snap_refresh.dp_rank, snap_refresh.sequence_number),
        (Some(0), 100)
    );
    assert_eq!(record_of(&snap_refresh).sample, 2);
    assert_eq!(record_of(&snap_refresh).token_usage, 0.803);
    assert_eq!(snap_sub.sent.get(&Some(1)), None);

    let c2 = next_batch(&mut snap_sub).await;
    assert!(!load_only_marker(&c2));
    assert_eq!((c2.dp_rank, c2.sequence_number), (Some(1), 49));
    assert_eq!(record_of(&c2).sample, 3);
    assert_eq!(snap_sub.sent.get(&Some(1)), Some(&49));
}

#[tokio::test(start_paused = true)]
async fn rate_limited_stamps_and_trailing_refreshes_preserve_age_ms() {
    struct AgedPrefillSource {
        sampled_at: Mutex<Instant>,
        measured_at: Mutex<tokio::time::Instant>,
        age_ms: u32,
    }
    impl LoadSource for AgedPrefillSource {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad {
                running_requests: 1,
                age_ms: self.age_ms,
                estimated_running_prefill_tokens: Some(1_000.0),
                estimated_prefill_token_rate: Some(2_000.0),
                ..Default::default()
            })
        }

        fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
            let at = *self
                .sampled_at
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let measured_at = *self
                .measured_at
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.load(dp_rank).map(|record| LoadSample {
                record,
                sampled_at: Some(at),
                measured_at: Some(measured_at),
            })
        }
    }

    tokio::time::advance(Duration::from_millis(10)).await;
    let t0 = tokio::time::Instant::now();
    let s0 = t0.into_std();
    let source = Arc::new(AgedPrefillSource {
        sampled_at: Mutex::new(s0),
        measured_at: Mutex::new(t0 - Duration::from_millis(7)),
        age_ms: 25,
    });
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    let (tx, rx) = broadcast::channel(16);
    let (slot, source_installed) = load_slot(Some(Arc::clone(&source) as Arc<dyn LoadSource>));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: slot,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(100)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let send = |rank: i32, seq: u64| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };
    let set_measured = |at: tokio::time::Instant| {
        *source
            .measured_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = at;
    };

    send(0, 1);
    let r0_b1 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&r0_b1).age_ms, 32);

    tokio::time::advance(Duration::from_millis(12)).await;
    set_measured(tokio::time::Instant::now() - Duration::from_millis(7));
    send(0, 2);
    let r0_b2 = next_batch(&mut subscriber).await;
    assert!(r0_b2.load.is_none());

    tokio::time::advance(Duration::from_millis(1)).await;
    set_measured(tokio::time::Instant::now() - Duration::from_millis(7));
    *source
        .sampled_at
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = s0 + Duration::from_millis(1);
    send(0, 3);
    let r0_b3 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&r0_b3).age_ms, 32);
    assert_eq!(subscriber.clocks[0].trailing_refresh_at(), None);

    send(1, 1);
    let r1_b1 = next_batch(&mut subscriber).await;
    assert_eq!(record_of(&r1_b1).age_ms, 32);

    tokio::time::advance(Duration::from_millis(5)).await;
    send(0, 4);
    let r0_b4 = next_batch(&mut subscriber).await;
    assert!(r0_b4.load.is_none());
    send(1, 2);
    let r1_b2 = next_batch(&mut subscriber).await;
    assert!(r1_b2.load.is_none());

    set_measured(t0 + Duration::from_millis(31));
    let r0_trailing = next_batch(&mut subscriber).await;
    assert_eq!(tokio::time::Instant::now(), t0 + Duration::from_millis(38));
    assert!(load_only_marker(&r0_trailing));
    assert_eq!(
        (r0_trailing.dp_rank, r0_trailing.sequence_number),
        (Some(0), 4)
    );
    assert_eq!(record_of(&r0_trailing).age_ms, 32);

    tokio::time::advance(Duration::from_millis(15)).await;
    let r1_trailing = next_batch(&mut subscriber).await;
    assert!(load_only_marker(&r1_trailing));
    assert_eq!(
        (r1_trailing.dp_rank, r1_trailing.sequence_number),
        (Some(1), 2)
    );
    assert_eq!(record_of(&r1_trailing).age_ms, 47);

    set_measured(t0 + Duration::from_millis(1_093));
    let heartbeat = next_batch(&mut subscriber).await;
    assert_eq!(
        tokio::time::Instant::now(),
        t0 + Duration::from_millis(1_100)
    );
    assert!(load_only_marker(&heartbeat));
    assert_eq!(record_of(&heartbeat).age_ms, 32);
}

#[tokio::test]
async fn a_quiet_publishers_stream_sends_load_only_batches_and_heartbeats() {
    let loads = StubLoads::new(2, 0);
    let mut lab = start_lab_with_loads(
        Arc::clone(&loads),
        Duration::from_millis(20),
        Duration::from_millis(200),
        Duration::from_millis(600),
    )
    .await;
    let mut stream = lab.subscribe(0).expect("history");
    let first = read(&mut stream).await;
    assert_eq!(first.sequence_number, 0);
    let started = Instant::now();
    loads.set(5, 2);
    let change = read(&mut stream).await;
    let record = record_of(&change);
    assert!(load_only_marker(&change), "{change:?}");
    assert_eq!((change.sequence_number, change.events.len()), (0, 0));
    assert_eq!((record.running_requests, record.waiting_requests), (5, 2));
    assert_eq!(record.cache_hit_rate, Some(0.5));
    assert!(
        started.elapsed() < Duration::from_millis(150),
        "the change took {:?}",
        started.elapsed()
    );
    let mut gaps = Vec::new();
    let mut last = Instant::now();
    for _ in 0..4 {
        let beat = read(&mut stream).await;
        assert!(load_only_marker(&beat));
        assert_eq!(record_of(&beat).running_requests, 5);
        gaps.push(last.elapsed());
        last = Instant::now();
    }
    assert!(
        gaps[0] >= Duration::from_millis(150) && gaps[0] < Duration::from_millis(500),
        "first heartbeat after {:?}",
        gaps[0]
    );
    assert!(
        gaps[1] < Duration::from_millis(500),
        "second heartbeat after {:?}",
        gaps[1]
    );
    assert!(
        gaps[2] >= Duration::from_millis(500) && gaps[3] >= Duration::from_millis(500),
        "backed off: {gaps:?}"
    );
    lab.publish(1, &golden::bytes(golden::BATCH2)).await;
    let live = read(&mut stream).await;
    assert_eq!(live.sequence_number, 1);
    assert!(!load_only_marker(&live));
    let beat = read(&mut stream).await;
    assert!(load_only_marker(&beat));
    assert_eq!(beat.sequence_number, 1, "repeats the last sequence sent");
}

fn load_only_marker(batch: &common::KvEventBatch) -> bool {
    batch.load.as_ref().is_some_and(|load| load.load_only)
}

#[tokio::test]
async fn a_heartbeat_reads_the_source_once() {
    let loads = StubLoads::new(2, 0);
    let interval = Duration::from_millis(50);
    let lab = start_lab_with_loads(Arc::clone(&loads), interval, interval, interval).await;
    let mut stream = lab.subscribe(0).expect("history");
    let first = read(&mut stream).await;
    assert!(!load_only_marker(&first));
    let before = loads.asked.load(Ordering::Relaxed);
    for _ in 0..10 {
        let beat = read(&mut stream).await;
        assert!(load_only_marker(&beat), "{beat:?}");
    }
    let reads = loads.asked.load(Ordering::Relaxed) - before;
    assert!(
        (10..=11).contains(&reads),
        "{reads} reads of the source for ten heartbeats"
    );
}

#[test]
fn a_growing_engine_silence_changes_the_record_once_a_second() {
    let mut last = common::EngineLoad::default();
    let mut current = last.clone();
    current.engine_silence_ms = Some(900);
    assert!(load_changed(&last, &current), "a silence appearing");
    last.engine_silence_ms = Some(100);
    assert!(!load_changed(&last, &current), "within the same second");
    current.engine_silence_ms = Some(1_000);
    assert!(load_changed(&last, &current), "a whole second crossed");
    current.engine_silence_ms = None;
    assert!(load_changed(&last, &current), "the silence ending");
}

#[tokio::test]
async fn a_live_batch_is_the_engines_progress_a_duplicate_a_heartbeat_and_a_replay_are_not() {
    let loads = StubLoads::new(2, 0);
    let mut lab = start_lab_with_loads(
        Arc::clone(&loads),
        Duration::from_millis(20),
        Duration::from_millis(100),
        Duration::from_millis(100),
    )
    .await;
    wait_progress(&loads, 1).await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;
    wait_progress(&loads, 2).await;
    let mut stream = lab.subscribe(0).expect("history");
    let mut beats = 0;
    while beats < 2 {
        if load_only_marker(&read(&mut stream).await) {
            beats += 1;
        }
    }
    lab.publish(1, &batch2).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(lab.relay.counts().relayed, 2, "a duplicate is not relayed");
    assert_eq!(
        loads.progress(),
        2,
        "two heartbeats and a duplicate are not progress"
    );
    let late_loads = StubLoads::new(1, 0);
    let mut late = start_lab(100, true).await;
    late.relay
        .set_load_source(Arc::<StubLoads>::clone(&late_loads));
    let request = late.publish_until_replay_requested(3, &batch2, 0).await;
    late.send_replay(
        &request,
        &[
            (0, batch2.clone()),
            (1, batch2.clone()),
            (2, batch2.clone()),
        ],
    )
    .await;
    wait_relayed(&late.relay, 4).await;
    wait_progress(&late_loads, 1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        late_loads.progress(),
        1,
        "one live batch among the four relayed"
    );
}

async fn start_lab_without_replay_socket_yet() -> (Lab, String) {
    let mut publisher = PubSocket::new();
    let endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("publisher binds")
        .to_string();
    let replay_endpoint = format!(
        "tcp://127.0.0.1:{}",
        portpicker::pick_unused_port().expect("a free replay port")
    );
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint,
            replay_endpoint: Some(replay_endpoint.clone()),
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches: 100,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: DEFAULT_LOAD_TICK,
        heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
    });
    relay.start();
    (
        Lab {
            publisher,
            router: None,
            relay,
            prime_payload: None,
        },
        replay_endpoint,
    )
}

async fn wait_relayed(relay: &KvEventRelay, count: u64) {
    for _ in 0..250 {
        if relay.counts().relayed >= count {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "the relay relayed {} batches, not {count}",
        relay.counts().relayed
    );
}

impl Lab {
    async fn publish(&mut self, sequence: u64, payload: &[u8]) {
        self.publisher
            .send(golden::frame(b"kv", sequence, payload))
            .await
            .expect("publish");
    }

    async fn prime(&mut self) {
        let payload = self
            .prime_payload
            .clone()
            .unwrap_or_else(|| golden::bytes(golden::BATCH1));
        for _ in 0..250 {
            self.publish(0, &payload).await;
            if self.relay.counts().relayed >= 1 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the relay never saw sequence 0");
    }

    async fn prime_with(&mut self, payload: &[u8]) {
        self.prime_payload = Some(payload.to_vec());
        self.prime().await;
    }

    fn subscribe(&self, cursor: u64) -> Result<BoxStream<common::KvEventBatch>, Status> {
        self.relay.subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: cursor,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
    }

    fn subscribe_from_the_start(
        &self,
        cursor: u64,
    ) -> Result<BoxStream<common::KvEventBatch>, Status> {
        self.relay.subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: cursor,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
    }

    async fn answer_replay(&mut self, start: u64, replies: &[(u64, Vec<u8>)]) {
        let router = self.router.as_mut().expect("a replay socket");
        let request = timeout(MOCK_DEADLINE, router.recv())
            .await
            .expect("a replay request in time")
            .expect("request");
        let frames = replay_request_frames(&request, start);
        self.send_replay(&frames, replies).await;
    }

    async fn publish_until_replay_requested(
        &mut self,
        sequence: u64,
        payload: &[u8],
        start: u64,
    ) -> Vec<Vec<u8>> {
        let router = self.router.as_mut().expect("a replay socket");
        for _ in 0..250 {
            self.publisher
                .send(golden::frame(b"kv", sequence, payload))
                .await
                .expect("publish");
            if let Ok(request) = timeout(Duration::from_millis(20), router.recv()).await {
                return replay_request_frames(&request.expect("request"), start);
            }
        }
        panic!("the relay never asked the replay socket");
    }

    async fn replay_requested(&mut self, start: u64) -> Vec<Vec<u8>> {
        let router = self.router.as_mut().expect("a replay socket");
        let request = timeout(Duration::from_secs(5), router.recv())
            .await
            .expect("a replay request in time")
            .expect("request");
        replay_request_frames(&request, start)
    }

    async fn send_truncated_replay(&mut self, frames: &[Vec<u8>], replies: &[(u64, Vec<u8>)]) {
        let router = self.router.as_mut().expect("a replay socket");
        for (sequence, payload) in replies {
            let mut reply = ZmqMessage::from(frames[0].clone());
            reply.push_back(Vec::new().into());
            reply.push_back(b"kv".to_vec().into());
            reply.push_back(sequence.to_be_bytes().to_vec().into());
            reply.push_back(payload.clone().into());
            router.send(reply).await.expect("reply");
        }
    }

    async fn send_replay(&mut self, frames: &[Vec<u8>], replies: &[(u64, Vec<u8>)]) {
        let router = self.router.as_mut().expect("a replay socket");
        for (sequence, payload) in replies {
            let mut reply = ZmqMessage::from(frames[0].clone());
            reply.push_back(Vec::new().into());
            reply.push_back(b"kv".to_vec().into());
            reply.push_back(sequence.to_be_bytes().to_vec().into());
            reply.push_back(payload.clone().into());
            router.send(reply).await.expect("reply");
        }
        let mut end = ZmqMessage::from(frames[0].clone());
        end.push_back(Vec::new().into());
        end.push_back(Vec::new().into());
        end.push_back(END_SEQUENCE.to_vec().into());
        end.push_back(Vec::new().into());
        router.send(end).await.expect("end marker");
    }
}

fn replay_request_frames(request: &ZmqMessage, start: u64) -> Vec<Vec<u8>> {
    let frames: Vec<Vec<u8>> = request.iter().map(|frame| frame.to_vec()).collect();
    assert_eq!(frames.len(), 3, "[identity, empty, start]");
    assert_eq!(frames[1], b"");
    assert_eq!(frames[2], start.to_be_bytes());
    frames
}

fn refused(result: Result<BoxStream<common::KvEventBatch>, Status>) -> Status {
    match result {
        Err(status) => status,
        Ok(_) => panic!("the subscription was accepted"),
    }
}

// Reads wait under the suite's standing deadline because a loaded host can hold a single read for
// seconds.
async fn read(stream: &mut BoxStream<common::KvEventBatch>) -> common::KvEventBatch {
    timeout(MOCK_DEADLINE, stream.next())
        .await
        .expect("a batch in time")
        .expect("stream open")
        .expect("a batch")
}

async fn read_event(
    stream: &mut BoxStream<common::KvEventBatch>,
    missing: &str,
) -> common::KvEventBatch {
    timeout(MOCK_DEADLINE, async {
        loop {
            let batch = stream.next().await.expect("stream open").expect("a batch");
            if !load_only_marker(&batch) {
                return batch;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {missing}"))
}

async fn read_error(stream: &mut BoxStream<common::KvEventBatch>) -> Status {
    timeout(MOCK_DEADLINE, stream.next())
        .await
        .expect("an item in time")
        .expect("stream open")
        .expect_err("an error")
}

async fn read_end(stream: &mut BoxStream<common::KvEventBatch>) {
    assert!(timeout(MOCK_DEADLINE, stream.next())
        .await
        .expect("the end in time")
        .is_none());
}

/// The next `count` batches as `(sequence, replayed)`.
async fn marks(stream: &mut BoxStream<common::KvEventBatch>, count: usize) -> Vec<(u64, bool)> {
    let mut seen = Vec::with_capacity(count);
    for _ in 0..count {
        let batch = read(stream).await;
        seen.push((batch.sequence_number, batch.replayed));
    }
    seen
}

#[tokio::test]
async fn history_serves_a_cursor_inside_the_window_then_live() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    for sequence in 1..=5 {
        lab.publish(sequence, &batch2).await;
    }
    wait_relayed(&lab.relay, 6).await;

    let mut stream = lab.subscribe(2).expect("inside the window");
    for expected in 3..=5 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    lab.publish(6, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 6);

    let mut caught_up = lab.subscribe(6).expect("at the newest");
    lab.publish(7, &batch2).await;
    assert_eq!(read(&mut caught_up).await.sequence_number, 7);
    assert_eq!(read(&mut stream).await.sequence_number, 7);
    assert_eq!(lab.relay.counts().served_from_history, 2);
}

#[tokio::test]
async fn a_window_served_from_zero_or_from_a_cursor_is_marked_replayed_and_live_batches_are_not() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    for sequence in 1..=3 {
        lab.publish(sequence, &batch2).await;
    }
    wait_relayed(&lab.relay, 4).await;

    let mut from_zero = lab.subscribe(0).expect("the whole window");
    assert_eq!(
        marks(&mut from_zero, 4).await,
        [(0, true), (1, true), (2, true), (3, true)]
    );
    let mut resumed = lab.subscribe(1).expect("inside the window");
    assert_eq!(marks(&mut resumed, 2).await, [(2, true), (3, true)]);

    lab.publish(4, &batch2).await;
    for stream in [&mut from_zero, &mut resumed] {
        assert_eq!(marks(stream, 1).await, [(4, false)]);
    }
}

#[tokio::test]
async fn cursors_outside_the_window_are_out_of_range() {
    let fresh = start_lab(10, false).await;
    let status = refused(fresh.subscribe(1));
    assert_eq!(status.code(), tonic::Code::OutOfRange);
    assert!(status.message().contains("holds no history yet"));

    let mut lab = start_lab(3, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    for sequence in 1..=9 {
        lab.publish(sequence, &batch2).await;
    }
    wait_relayed(&lab.relay, 10).await;
    let mut stream = lab.subscribe(6).expect("the oldest batch is wanted");
    for expected in 7..=9 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    let behind = refused(lab.subscribe(5));
    assert_eq!(behind.code(), tonic::Code::OutOfRange);
    assert!(behind.message().contains("from sequence 7"));
    let ahead = refused(lab.subscribe(20));
    assert_eq!(ahead.code(), tonic::Code::OutOfRange);
    assert!(ahead.message().contains("publisher restarted"));
    assert_eq!(lab.relay.counts().out_of_range, 2);
}

#[tokio::test]
async fn a_subscriber_without_a_cursor_gets_the_whole_history_or_a_snapshot() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    lab.publish(2, &batch2).await;
    wait_relayed(&lab.relay, 3).await;
    let mut stream = lab.subscribe(0).expect("live");
    for expected in 0..=2 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    lab.publish(3, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 3);

    let mut late = start_lab(100, false).await;
    for _ in 0..250 {
        late.publish(5, &batch2).await;
        if late.relay.counts().relayed >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(late.relay.counts().relayed, 1, "the relay saw sequence 5");
    let mut stream = late.subscribe(0).expect("a snapshot");
    let chunk = read(&mut stream).await;
    assert_eq!(chunk.sequence_number, 5, "cut at the newest sequence");
    assert_eq!(
        chunk.snapshot,
        Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 1,
            unknown_before: 5,
        }),
        "the five sequences before the relay joined are unknown"
    );
    assert_eq!(
        chunk.dp_rank,
        Some(0),
        "the socket's rank, not the rank the payload names"
    );
    assert!(is_cleared(&chunk.events[0]));
    assert_eq!(stored_hashes(&chunk), vec![(Some(41), vec![42])]);
    late.publish(6, &batch2).await;
    assert_eq!(
        read(&mut stream).await.sequence_number,
        6,
        "live from the next sequence"
    );
    assert_eq!(late.relay.counts().served_snapshots, 1);
}

#[tokio::test]
async fn a_publisher_gap_is_filled_from_the_engines_replay() {
    let mut lab = start_lab(100, true).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;
    let mut stream = lab.subscribe(1).expect("caught up");

    lab.publish(4, &batch2).await;
    lab.answer_replay(
        2,
        &[
            (2, batch2.clone()),
            (3, batch2.clone()),
            (4, batch2.clone()),
        ],
    )
    .await;
    for expected in 2..=4 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    lab.publish(5, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 5);
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.publisher_gaps,
            counts.gap_batches_recovered,
            counts.gap_batches_lost
        ),
        (1, 2, 0)
    );
    assert_eq!(
        counts.relayed, 6,
        "the replay gave 2 and 3, and 4 came live"
    );
    let mut resumed = lab.subscribe(1).expect("served");
    for expected in 2..=5 {
        assert_eq!(read(&mut resumed).await.sequence_number, expected);
    }
}

#[tokio::test]
async fn a_gap_the_engine_cannot_fill_leaves_a_hole_not_a_dead_end() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;
    let mut stream = lab.subscribe(1).expect("caught up");
    lab.publish(4, &batch2).await;
    assert_eq!(
        read(&mut stream).await.sequence_number,
        4,
        "the live stream jumps"
    );
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.publisher_gaps,
            counts.gap_batches_recovered,
            counts.gap_batches_lost
        ),
        (1, 0, 2)
    );
    // A resume from inside the hole or before it skips it, as the gateway
    // then settles the gap itself instead of looping on OUT_OF_RANGE.
    let mut from_before = lab.subscribe(1).expect("served");
    assert_eq!(read(&mut from_before).await.sequence_number, 4);
    let mut from_inside = lab.subscribe(2).expect("served");
    assert_eq!(read(&mut from_inside).await.sequence_number, 4);
    let mut no_cursor = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut no_cursor).await;
    assert_eq!(chunk.sequence_number, 4);
    assert_eq!(chunk.snapshot.as_ref().map(|chunk| chunk.blocks), Some(2));
    assert_eq!(
        stored_hashes(&chunk),
        vec![(Some(41), vec![42]), (Some(41), vec![42])]
    );
    lab.publish(5, &batch2).await;
    assert_eq!(read(&mut no_cursor).await.sequence_number, 5);
}

#[tokio::test]
async fn a_partial_replay_recovers_what_it_can_and_loses_the_rest() {
    let mut lab = start_lab(100, true).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    let mut stream = lab.subscribe(0).expect("live");
    assert_eq!(read(&mut stream).await.sequence_number, 0);
    lab.publish(5, &batch2).await;
    lab.answer_replay(1, &[(3, batch2.clone()), (4, batch2.clone())])
        .await;
    for expected in [3, 4, 5] {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.gap_batches_recovered, counts.gap_batches_lost),
        (2, 2)
    );
}

#[tokio::test]
async fn undecodable_payloads_relay_as_empty_batches() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let mut stream = lab.subscribe(0).expect("live");
    assert_eq!(read(&mut stream).await.events.len(), 4);
    lab.publish(1, b"not msgpack").await;
    let empty = read(&mut stream).await;
    assert_eq!((empty.sequence_number, empty.events.len()), (1, 0));
    let mut short = ZmqMessage::from(b"kv".to_vec());
    short.push_back(2u64.to_be_bytes().to_vec().into());
    lab.publisher.send(short).await.expect("publish");
    lab.publish(2, &golden::bytes(golden::BATCH2)).await;
    assert_eq!(
        read(&mut stream).await.sequence_number,
        2,
        "a short frame is nothing"
    );
    assert_eq!(lab.relay.counts().undecodable_batches, 1);
}

#[tokio::test]
async fn a_sequence_regression_ends_live_streams_and_clears_the_history() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    for sequence in 1..=3 {
        lab.publish(sequence, &batch2).await;
    }
    wait_relayed(&lab.relay, 4).await;
    let mut stream = lab.subscribe(0).expect("whole history");
    for expected in 0..=3 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }

    lab.publish(0, &batch2).await;
    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(status.message().contains("restarted"));
    read_end(&mut stream).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let stale = refused(lab.subscribe(3));
    assert_eq!(stale.code(), tonic::Code::OutOfRange);
    let mut fresh = lab
        .subscribe(0)
        .expect("the new incarnation from its start");
    assert_eq!(read(&mut fresh).await.sequence_number, 0);
    lab.publish(1, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 1);
}

fn cleared_payload() -> Vec<u8> {
    let batch = serde_json::json!([1700000002.0, [{"type": "AllBlocksCleared"}], 0]);
    rmp_serde::to_vec_named(&batch).expect("encodes")
}

#[test]
fn restart_rules_read_the_same_on_every_wire() {
    let mut record = RankRecord {
        cursor: Some(500),
        started_at: Some(0),
        ..RankRecord::new(10, usize::MAX)
    };
    let restart = |reason| Admission::Restart { reason, last: 500 };
    assert_eq!(record.admit(501, false), Admission::Accept);
    assert_eq!(
        record.admit(501, true),
        Admission::Accept,
        "a flush continues the sequence"
    );
    assert_eq!(
        record.admit(503, false),
        Admission::Gap { from: 501, to: 502 }
    );
    assert_eq!(record.admit(500, false), Admission::Duplicate);
    assert_eq!(
        record.admit(500, true),
        restart(RestartReason::StartupClear)
    );
    assert_eq!(
        record.admit(499, false),
        restart(RestartReason::SequenceRegression)
    );
    assert_eq!(
        record.admit(0, false),
        restart(RestartReason::CounterRestarted)
    );
    assert_eq!(
        record.admit(1, true),
        restart(RestartReason::CounterRestarted)
    );
    record.cursor = Some(1);
    assert_eq!(record.admit(1, false), Admission::Duplicate);
    assert_eq!(
        record.admit(1, true),
        Admission::Restart {
            reason: RestartReason::StartupClear,
            last: 1
        }
    );
    assert_eq!(
        record.admit(0, false),
        Admission::Restart {
            reason: RestartReason::SequenceRegression,
            last: 1
        }
    );
    record.cursor = None;
    assert_eq!(
        record.admit(7, true),
        Admission::Accept,
        "no cursor yet: anything goes"
    );
    let payload = |seq: u64| format!("batch {seq} at {}", seq as f64 / 100.0).into_bytes();
    let garbage = |seq: u64| vec![0xc1, seq as u8];
    let digests = |seqs: RangeInclusive<u64>| ReplayedAhead {
        digests: seqs
            .map(|seq| {
                let bytes = if seq == 499 {
                    garbage(seq)
                } else {
                    payload(seq)
                };
                (seq, PayloadDigest::of(&bytes))
            })
            .collect(),
        ..ReplayedAhead::default()
    };
    record.cursor = Some(500);
    record.replayed_ahead = Some(digests(495..=500));
    assert_eq!(
        record.admit_live(497, false, &payload(497)),
        Admission::Duplicate
    );
    assert_eq!(
        record.admit_live(500, true, &payload(500)),
        Admission::Duplicate
    );
    assert_eq!(
        record.admit_live(499, false, &garbage(499)),
        Admission::Duplicate
    );
    assert_eq!(
        record.admit_live(499, false, &garbage(7)),
        restart(RestartReason::SequenceRegression),
        "another undecodable payload is no copy"
    );
    assert_eq!(
        record.admit_live(497, false, &garbage(497)),
        restart(RestartReason::SequenceRegression)
    );
    assert_eq!(
        record.admit_live(497, false, &payload(496)),
        restart(RestartReason::SequenceRegression),
        "another sequence's payload is no copy either"
    );
    assert_eq!(
        record.admit_live(494, false, &payload(494)),
        restart(RestartReason::SequenceRegression)
    );
    assert_eq!(
        record.admit_live(501, false, &payload(501)),
        Admission::Accept
    );
    // The cursor's own sequence, which the sequence alone reads as a
    // duplicate: the replay's payload is the copy, another is a restart.
    assert_eq!(
        record.admit_live(500, false, &payload(500)),
        Admission::Duplicate
    );
    assert_eq!(
        record.admit_live(500, false, &payload(499)),
        restart(RestartReason::ReplayedPayloadChanged)
    );
    // With no replay to compare, a repeat of the cursor stays a duplicate.
    let replayed = record.replayed_ahead.take();
    assert_eq!(
        record.admit_live(500, false, &payload(499)),
        Admission::Duplicate
    );
    record.replayed_ahead = replayed;
    // A replay from the publisher's first batch: the live copy of 0 or 1 is
    // a duplicate by its payload; another payload is the restart.
    record.replayed_ahead = Some(digests(0..=500));
    assert_eq!(
        record.admit_live(0, true, &payload(0)),
        Admission::Duplicate
    );
    assert_eq!(
        record.admit_live(1, false, &payload(1)),
        Admission::Duplicate
    );
    assert_eq!(
        record.admit_live(1, false, b"batch 1 of a new incarnation"),
        restart(RestartReason::CounterRestarted)
    );
    assert_eq!(
        record.admit_live(0, false, &garbage(0)),
        restart(RestartReason::CounterRestarted)
    );
}

#[tokio::test]
async fn the_engines_startup_clear_under_a_passed_cursor_is_a_restart() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    for sequence in 1..=3 {
        lab.publish(sequence, &batch2).await;
    }
    wait_relayed(&lab.relay, 4).await;
    let mut stream = lab.subscribe(3).expect("caught up");
    lab.publish(3, &batch2).await;
    lab.publish(4, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 4);

    lab.publish(2, &cleared_payload()).await;
    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert_eq!(lab.relay.counts().publisher_restarts, 1);
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!((chunk.sequence_number, chunk.events.len()), (2, 1));
    assert!(is_cleared(&chunk.events[0]));
    lab.publish(3, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 3);
}

#[tokio::test]
async fn a_counter_back_at_its_start_is_a_restart() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    for sequence in 1..=5 {
        lab.publish(sequence, &batch2).await;
    }
    wait_relayed(&lab.relay, 6).await;
    let mut stream = lab.subscribe(5).expect("caught up");
    lab.publish(1, &batch2).await;
    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    read_end(&mut stream).await;
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 1);
    assert_eq!(stored_hashes(&chunk), vec![(Some(41), vec![42])]);
    lab.publish(2, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 2);
    let mut resumed = lab.subscribe(1).expect("inside the new window");
    assert_eq!(read(&mut resumed).await.sequence_number, 2);
}

#[tokio::test]
async fn a_publisher_already_counting_when_the_relay_joins_is_replayed_from_its_start() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(3, &batch2, 0).await;
    lab.send_replay(
        &request,
        &[
            (0, batch2.clone()),
            (1, batch2.clone()),
            (2, batch2.clone()),
            (3, batch2.clone()),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 4).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.unknown_before_start,
            counts.publisher_gaps,
        ),
        (3, 0, 0, 0),
        "{counts:?}"
    );
    let mut stream = lab.subscribe(0).expect("the whole history");
    for expected in 0..=3 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    lab.publish(4, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 4);
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.served_from_history, counts.served_snapshots),
        (1, 0)
    );
}

/// A replay-socket send high-water mark drops the rest of a burst, end marker included, so a page
/// that goes quiet without one is asked again from after its last batch.
#[tokio::test]
async fn a_replay_cut_at_the_engines_send_mark_is_asked_again_from_where_it_stopped() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(4, &batch2, 0).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(2).await;
    lab.send_truncated_replay(&request, &[(2, batch2.clone())])
        .await;
    let request = lab.replay_requested(3).await;
    lab.send_replay(&request, &[(3, batch2.clone()), (4, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 5).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.unknown_before_start,
        ),
        (4, 0, 0),
        "{counts:?}"
    );
    let mut stream = lab.subscribe(0).expect("the whole history");
    for expected in 0..=4 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
}

/// An end marker on a page that reached the send mark may have got in after the mark dropped
/// earlier batches, so the next page must confirm it.
#[tokio::test]
async fn an_end_marker_at_the_send_mark_is_confirmed_by_another_page() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(1_001, &batch2, 0).await;
    let burst: Vec<(u64, Vec<u8>)> = (0..1_000)
        .map(|sequence| (sequence, batch2.clone()))
        .collect();
    lab.send_replay(&request, &burst).await;
    let request = lab.replay_requested(1_000).await;
    lab.send_replay(
        &request,
        &[(1_000, batch2.clone()), (1_001, batch2.clone())],
    )
    .await;
    wait_relayed(&lab.relay, 1_002).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.unknown_before_start,
        ),
        (1_001, 0, 0),
        "{counts:?}"
    );
}

#[tokio::test]
async fn a_buffer_that_rolls_between_pages_loses_what_it_dropped() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(5, &batch2, 0).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(2).await;
    lab.send_replay(&request, &[(4, batch2.clone()), (5, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 4).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.gap_batches_recovered, counts.gap_batches_lost),
        (3, 2),
        "{counts:?}"
    );
}

#[tokio::test]
async fn a_gap_the_replay_buffer_rolled_past_is_lost_not_relayed_ahead() {
    let mut lab = start_lab(100, true).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;
    lab.publish(5, &batch2).await;
    let request = lab.replay_requested(2).await;
    lab.send_replay(&request, &[(8, batch2.clone()), (9, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 3).await;
    lab.publish(6, &batch2).await;
    wait_relayed(&lab.relay, 4).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.publisher_restarts,
        ),
        (4, 0, 3, 0),
        "{counts:?}"
    );
}

#[tokio::test]
async fn a_replay_page_that_skips_ahead_is_asked_again_from_the_skip() {
    let mut lab = start_lab(100, true).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;
    let mut stream = lab.subscribe(1).expect("caught up");
    lab.publish(5, &batch2).await;
    let request = lab.replay_requested(2).await;
    lab.send_truncated_replay(&request, &[(2, batch2.clone()), (4, batch2.clone())])
        .await;
    let request = lab.replay_requested(3).await;
    lab.send_replay(&request, &[(3, batch2.clone()), (4, batch2.clone())])
        .await;
    for expected in 2..=5 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.gap_batches_recovered, counts.gap_batches_lost),
        (3, 0),
        "{counts:?}"
    );
}

#[tokio::test]
async fn a_replay_that_starts_past_zero_leaves_the_earlier_sequences_unknown() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(7, &batch2, 0).await;
    lab.send_replay(
        &request,
        &[
            (5, batch2.clone()),
            (6, batch2.clone()),
            (7, batch2.clone()),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 3).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.unknown_before_start,
        ),
        (2, 5, 5),
        "{counts:?}"
    );
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 7);
    assert_eq!(
        chunk.snapshot,
        Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 3,
            unknown_before: 5,
        })
    );
    let mut resumed = lab.subscribe(2).expect("served past the holes");
    for expected in [5, 6, 7] {
        assert_eq!(read(&mut resumed).await.sequence_number, expected);
    }
    lab.publish(8, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 8);
    assert_eq!(read(&mut resumed).await.sequence_number, 8);
}

#[tokio::test]
async fn a_relay_without_a_replay_socket_marks_the_batches_before_its_start_unknown() {
    let mut late = start_lab(100, false).await;
    let batch2 = golden::bytes(golden::BATCH2);
    for _ in 0..250 {
        late.publish(5, &batch2).await;
        if late.relay.counts().relayed >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let counts = late.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.gap_batches_lost,
            counts.unknown_before_start,
            counts.publisher_gaps,
        ),
        (1, 5, 5, 0),
        "{counts:?}"
    );
    let mut fresh = late.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!((chunk.sequence_number, chunk.dp_rank), (5, Some(0)));
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(5)
    );
    assert_eq!(stored_hashes(&chunk), vec![(Some(41), vec![42])]);
    let mut resumed = late.subscribe(3).expect("served past the holes");
    assert_eq!(read(&mut resumed).await.sequence_number, 5);
    late.publish(6, &batch2).await;
    assert_eq!(read(&mut resumed).await.sequence_number, 6);
    assert_eq!(read(&mut fresh).await.sequence_number, 6);
    assert_eq!(late.relay.counts().out_of_range, 0);
}

#[tokio::test]
async fn a_clear_after_a_late_join_ends_the_unknown_stretch() {
    let mut late = start_lab(100, false).await;
    let batch2 = golden::bytes(golden::BATCH2);
    for _ in 0..250 {
        late.publish(5, &batch2).await;
        if late.relay.counts().relayed >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(late.relay.counts().unknown_before_start, 5);
    late.publish(6, &golden::bytes(golden::BATCH1)).await;
    wait_relayed(&late.relay, 2).await;
    let mut fresh = late.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!((chunk.sequence_number, chunk.dp_rank), (6, Some(0)));
    assert_eq!(
        chunk.snapshot,
        Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 0,
            unknown_before: 0,
        }),
        "nothing from before the join is live any more"
    );
    assert_eq!(chunk.events.len(), 1);
    assert!(is_cleared(&chunk.events[0]));
    assert_eq!(late.relay.counts().unknown_before_start, 5);
    late.publish(7, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 7);
}

#[tokio::test]
async fn a_clear_among_the_replayed_batches_ends_the_unknown_stretch_too() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(7, &batch2, 0).await;
    lab.send_replay(
        &request,
        &[
            (5, batch2.clone()),
            (6, golden::bytes(golden::BATCH1)),
            (7, batch2.clone()),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 3).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.gap_batches_lost, counts.unknown_before_start),
        (5, 5),
        "{counts:?}"
    );
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 7);
    assert_eq!(
        chunk.snapshot,
        Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 1,
            unknown_before: 0,
        }),
        "sequence 6 cleared the cache: only 7's block is live and nothing before the \
         record matters"
    );
    assert_eq!(stored_hashes(&chunk), vec![(Some(41), vec![42])]);
}

#[test]
fn a_first_batch_at_the_counters_start_or_with_a_clear_is_not_a_late_join() {
    assert!(!joined_late(0, false));
    assert!(!joined_late(1, false));
    assert!(joined_late(2, false));
    assert!(!joined_late(2, true));
    assert!(joined_late(500, false));
}

#[tokio::test]
async fn the_relay_takes_the_publishers_replay_at_start_before_any_live_batch() {
    let mut lab = start_lab_without_replay_socket_yet().await;
    let (lab, replay_endpoint) = (&mut lab.0, lab.1);
    let batch2 = golden::bytes(golden::BATCH2);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut router = RouterSocket::new();
    router.bind(&replay_endpoint).await.expect("replay binds");
    lab.router = Some(router);
    lab.answer_replay(
        0,
        &[
            (1, batch2.clone()),
            (2, batch2.clone()),
            (3, batch2.clone()),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 3).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.primed_batches,
            counts.unknown_before_start,
            counts.gap_batches_lost,
            counts.publisher_gaps,
        ),
        (3, 0, 0, 0),
        "{counts:?}"
    );
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 3);
    assert_eq!(chunk.snapshot.as_ref().map(|chunk| chunk.blocks), Some(3));
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(0)
    );
    lab.publish(4, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 4);
    let mut resumed = lab.subscribe(2).expect("inside the window");
    for expected in [3, 4] {
        assert_eq!(read(&mut resumed).await.sequence_number, expected);
    }
}

#[tokio::test]
async fn a_first_subscriber_makes_an_empty_relay_ask_the_replay_again() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let mut stream = lab.subscribe(0).expect("live, nothing held");
    lab.answer_replay(
        0,
        &[
            (1, batch2.clone()),
            (2, batch2.clone()),
            (3, batch2.clone()),
        ],
    )
    .await;
    for expected in [1, 2, 3] {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.primed_batches,
            counts.unknown_before_start,
            counts.relayed
        ),
        (3, 0, 3),
        "{counts:?}"
    );
    lab.publish(4, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 4);
    let mut next = lab.subscribe(0).expect("a snapshot");
    assert_eq!(read(&mut next).await.sequence_number, 4);
    assert_eq!(lab.relay.counts().served_snapshots, 1);
}

#[tokio::test]
async fn what_the_relay_takes_from_the_engines_replay_reaches_a_subscriber_marked_replayed() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let mut stream = lab.subscribe(0).expect("live, nothing held");
    lab.answer_replay(
        0,
        &[
            (1, batch2.clone()),
            (2, batch2.clone()),
            (3, batch2.clone()),
        ],
    )
    .await;
    assert_eq!(
        marks(&mut stream, 3).await,
        [(1, true), (2, true), (3, true)],
        "the start replay"
    );
    lab.publish(4, &batch2).await;
    assert_eq!(marks(&mut stream, 1).await, [(4, false)]);

    lab.publish(7, &batch2).await;
    lab.answer_replay(
        5,
        &[
            (5, batch2.clone()),
            (6, batch2.clone()),
            (7, batch2.clone()),
        ],
    )
    .await;
    assert_eq!(
        marks(&mut stream, 3).await,
        [(5, true), (6, true), (7, false)],
        "the replay gave 5 and 6, and 7 came live"
    );
}

#[tokio::test]
async fn a_start_replay_that_begins_past_the_publishers_start_marks_the_rest_unknown() {
    let mut lab = start_lab_without_replay_socket_yet().await;
    let (lab, replay_endpoint) = (&mut lab.0, lab.1);
    let batch2 = golden::bytes(golden::BATCH2);
    let mut router = RouterSocket::new();
    router.bind(&replay_endpoint).await.expect("replay binds");
    lab.router = Some(router);
    lab.answer_replay(0, &[(6, batch2.clone()), (7, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 2).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.primed_batches,
            counts.unknown_before_start,
            counts.gap_batches_lost,
        ),
        (2, 6, 6),
        "{counts:?}"
    );
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 7);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(6)
    );
}

#[tokio::test]
async fn dropping_the_relay_closes_the_publisher_subscription() {
    let mut lab = start_lab(10, false).await;
    let mut monitor = lab.publisher.monitor();
    lab.prime().await;
    let mut stream = lab.subscribe(0).expect("live");
    assert_eq!(read(&mut stream).await.sequence_number, 0);
    drop(lab.relay);
    read_end(&mut stream).await;
    let disconnected = timeout(MOCK_DEADLINE, async {
        while let Some(event) = monitor.next().await {
            if matches!(event, SocketEvent::Disconnected(_)) {
                return true;
            }
        }
        false
    })
    .await
    .expect("the publisher notices in time");
    assert!(disconnected);
}
struct RankLab {
    publishers: Vec<PubSocket>,
    relay: Arc<KvEventRelay>,
}

async fn start_rank_lab(ranks: i32, history_batches: usize) -> RankLab {
    let lab = rank_lab(
        ranks,
        history_batches,
        [
            DEFAULT_LOAD_TICK,
            DEFAULT_HEARTBEAT_INTERVAL,
            DEFAULT_HEARTBEAT_BACKOFF,
        ],
    )
    .await;
    lab.relay.start();
    lab
}

fn emit_batch(relay: &KvEventRelay, batch: &common::KvEventBatch) {
    let encoded = EncodedBatch::new(batch);
    relay.preload([batch.clone()]);
    if relay.live.receiver_count() > 0 {
        let _ = relay.live.send(Live::Batch(encoded));
    }
}

/// The publishers of `ranks` ranks and a relay over them at the record
/// intervals `[tick, heartbeat, backoff]`, not started.
async fn rank_lab(
    ranks: i32,
    history_batches: usize,
    [load_tick, heartbeat_interval, heartbeat_backoff]: [Duration; 3],
) -> RankLab {
    let mut publishers = Vec::new();
    let mut sources = Vec::new();
    for rank in 0..ranks {
        let mut publisher = PubSocket::new();
        let endpoint = publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string();
        publishers.push(publisher);
        sources.push(RankSource {
            rank,
            endpoint,
            replay_endpoint: None,
            topic: None,
        });
    }
    let relay = KvEventRelay::new(RelayConfig {
        sources,
        topic: "kv".to_string(),
        history_batches,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick,
        heartbeat_interval,
        heartbeat_backoff,
    });
    RankLab { publishers, relay }
}

impl RankLab {
    async fn publish(&mut self, rank: usize, sequence: u64, payload: &[u8]) {
        self.publishers[rank]
            .send(golden::frame(b"kv", sequence, payload))
            .await
            .expect("publish");
    }

    async fn prime(&mut self) {
        let payload = store_payload(0.0, &[1], None);
        let ranks = self.publishers.len();
        for _ in 0..250 {
            for rank in 0..ranks {
                self.publish(rank, 0, &payload).await;
            }
            if self.relay.counts().relayed >= ranks as u64 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the relay never saw every rank's sequence 0");
    }

    /// [`Self::prime`], then `batches` recorded after every rank's sequence
    /// 0 once the priming's repeats (duplicates of 0 so far, a restart past
    /// it) have drained.
    async fn prime_then_preload(
        &mut self,
        batches: impl IntoIterator<Item = common::KvEventBatch>,
    ) {
        self.prime().await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        self.relay.preload(batches);
    }

    fn subscribe(&self, cursor: u64) -> Result<BoxStream<common::KvEventBatch>, Status> {
        self.relay.subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: cursor,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
    }
}

async fn tagged(
    stream: &mut BoxStream<common::KvEventBatch>,
    count: usize,
) -> Vec<(Option<i32>, u64)> {
    let mut seen = Vec::with_capacity(count);
    for _ in 0..count {
        let batch = read(stream).await;
        seen.push((batch.dp_rank, batch.sequence_number));
    }
    seen
}

#[tokio::test]
async fn every_rank_of_a_data_parallel_publisher_is_relayed_under_its_own_sequence() {
    let mut lab = start_rank_lab(2, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[2], Some(1))).await;
    lab.publish(0, 2, &store_payload(2.0, &[3], Some(2))).await;
    lab.publish(1, 1, &store_payload(1.0, &[12], Some(1))).await;
    wait_relayed(&lab.relay, 5).await;
    assert_eq!(lab.relay.live_ranks(), 2, "both ranks' blocks are recorded");

    let mut stream = lab.subscribe(0).expect("both windows");
    assert_eq!(
        tagged(&mut stream, 5).await,
        vec![
            (Some(0), 0),
            (Some(0), 1),
            (Some(0), 2),
            (Some(1), 0),
            (Some(1), 1)
        ]
    );
    lab.publish(1, 2, &store_payload(2.0, &[13], Some(12)))
        .await;
    lab.publish(0, 3, &store_payload(3.0, &[4], Some(3))).await;
    let mut live = tagged(&mut stream, 2).await;
    live.sort_unstable();
    assert_eq!(live, vec![(Some(0), 3), (Some(1), 2)]);
    assert_eq!(lab.relay.counts().served_from_history, 1);
}

struct RankedLoads;

impl LoadSource for RankedLoads {
    fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        Some(common::EngineLoad {
            running_requests: u32::try_from(dp_rank?).ok()? + 1,
            ..Default::default()
        })
    }
}

#[tokio::test]
async fn every_rank_of_a_quiet_publisher_keeps_its_own_heartbeat() {
    let mut lab = rank_lab(
        2,
        100,
        [
            Duration::from_millis(20),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ],
    )
    .await;
    lab.relay.set_load_source(Arc::new(RankedLoads));
    lab.relay.start();
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[2], Some(1))).await;
    wait_relayed(&lab.relay, 3).await;
    lab.publish(1, 1, &store_payload(1.0, &[12], Some(1))).await;
    wait_relayed(&lab.relay, 4).await;
    let mut stream = lab.subscribe(0).expect("both windows");
    let mut replayed = Vec::with_capacity(4);
    for _ in 0..4 {
        let batch = read_event(&mut stream, "replayed multi-rank batch").await;
        replayed.push((batch.dp_rank, batch.sequence_number));
    }
    assert_eq!(
        replayed,
        vec![(Some(0), 0), (Some(0), 1), (Some(1), 0), (Some(1), 1)]
    );
    let mut beats: BTreeMap<Option<i32>, Vec<(u64, u32)>> = BTreeMap::new();
    for _ in 0..8 {
        let beat = read(&mut stream).await;
        assert!(
            load_only_marker(&beat) && beat.events.is_empty(),
            "{beat:?}"
        );
        beats
            .entry(beat.dp_rank)
            .or_default()
            .push((beat.sequence_number, record_of(&beat).running_requests));
    }
    for (rank, running) in [(0, 1), (1, 2)] {
        let own = beats.get(&Some(rank)).map_or(&[][..], Vec::as_slice);
        assert!(own.len() >= 3, "rank {rank}'s heartbeats: {beats:?}");
        assert!(
            own.iter().all(|&beat| beat == (1, running)),
            "rank {rank}'s heartbeats: {beats:?}"
        );
    }
}

/// Grand Central's `has-room` dates a lone rank's estimate by its arrival, for this order.
#[tokio::test]
async fn a_lone_ranks_record_leaves_the_relay_on_the_poll_that_reads_it() {
    /// A load that holds how often it was read.
    struct Readings(AtomicU64);
    impl LoadSource for Readings {
        fn load(&self, _: Option<i32>) -> Option<common::EngineLoad> {
            let reading = self.0.fetch_add(1, Ordering::Relaxed) + 1;
            Some(common::EngineLoad {
                waiting_uncached_tokens: u32::try_from(reading).ok(),
                ..Default::default()
            })
        }
    }

    let loads = Arc::new(Readings(AtomicU64::new(0)));
    let read_so_far = || loads.0.load(Ordering::Relaxed);
    let interval = Duration::from_millis(5);
    let mut lab = rank_lab(1, 100, [interval; 3]).await;
    lab.relay
        .set_load_source(Arc::clone(&loads) as Arc<dyn LoadSource>);
    lab.relay.start();
    lab.prime().await;
    let mut stream = lab.subscribe(0).expect("history");
    let (mut alone, mut with_events) = (0, 0);
    for sequence in 1..=20 {
        let payload = store_payload(1.0, &[sequence as i64 + 1], Some(1));
        lab.publish(0, sequence, &payload).await;
        wait_relayed(&lab.relay, sequence + 1).await;
        // An event batch waits here, and a record is due beside it.
        tokio::time::sleep(interval * 2).await;
        for _ in 0..2 {
            let next = poll_fn(|cx| {
                let before = read_so_far();
                let batch = stream.poll_next_unpin(cx);
                batch.map(|batch| (batch, before))
            });
            let (batch, before) = timeout(Duration::from_secs(5), next)
                .await
                .expect("a batch in time");
            let batch = batch.expect("the stream is open").expect("a batch");
            let reading = record_of(&batch).waiting_uncached_tokens.map(u64::from);
            assert_eq!(reading, Some(read_so_far()), "the newest reading");
            assert!(reading > Some(before), "read on this poll");
            if load_only_marker(&batch) {
                alone += 1;
            } else {
                with_events += 1;
            }
        }
    }
    assert!(alone > 0 && with_events > 0, "{alone}, {with_events}");
}

#[tokio::test]
async fn a_quiet_rank_keeps_its_own_heartbeat_while_another_publishes() {
    let mut lab = rank_lab(
        2,
        200,
        [
            Duration::from_millis(20),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ],
    )
    .await;
    lab.relay.set_load_source(Arc::new(RankedLoads));
    lab.relay.start();
    lab.prime().await;
    let mut stream = lab.subscribe(0).expect("both windows");
    assert_eq!(
        tagged(&mut stream, 2).await,
        vec![(Some(0), 0), (Some(1), 0)]
    );
    let mut quiet_ranks_beats = Vec::new();
    // Rank 0 publishes about every 10 ms, under the 20 ms tick, so a tick re-armed per batch
    // would never fire.
    for sequence in 1..=80u64 {
        let block = i64::try_from(sequence).expect("a small sequence");
        lab.publish(0, sequence, &store_payload(1.0, &[block + 1], Some(block)))
            .await;
        while let Ok(batch) = timeout(Duration::from_millis(10), read(&mut stream)).await {
            if batch.dp_rank == Some(1) {
                assert!(load_only_marker(&batch), "{batch:?}");
                quiet_ranks_beats.push((batch.sequence_number, record_of(&batch).running_requests));
            }
        }
    }
    assert!(
        quiet_ranks_beats.len() >= 3,
        "rank 1's heartbeats beside rank 0's traffic: {quiet_ranks_beats:?}"
    );
    assert!(
        quiet_ranks_beats.iter().all(|&beat| beat == (0, 2)),
        "{quiet_ranks_beats:?}"
    );
}

#[tokio::test]
async fn a_resumed_quiet_stream_repeats_its_cursor_in_its_heartbeats() {
    let mut lab = start_lab_with_loads(
        StubLoads::new(2, 0),
        Duration::from_millis(20),
        Duration::from_millis(100),
        Duration::from_millis(300),
    )
    .await;
    let batch2 = golden::bytes(golden::BATCH2);
    for sequence in 1..=3 {
        lab.publish(sequence, &batch2).await;
    }
    wait_relayed(&lab.relay, 4).await;
    let mut stream = lab.subscribe(3).expect("at the newest");
    for _ in 0..2 {
        let beat = timeout(Duration::from_secs(2), read(&mut stream))
            .await
            .expect("a resumed stream's heartbeat while its publisher is quiet");
        assert!(load_only_marker(&beat), "{beat:?}");
        assert_eq!((beat.sequence_number, beat.events.len()), (3, 0));
    }
}

#[tokio::test]
async fn a_cursor_on_a_relay_over_several_ranks_is_refused_for_a_resubscription_from_zero() {
    let mut lab = start_rank_lab(2, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[2], Some(1))).await;
    lab.publish(0, 2, &store_payload(2.0, &[3], Some(2))).await;
    lab.publish(1, 1, &store_payload(1.0, &[12], Some(1))).await;
    wait_relayed(&lab.relay, 5).await;

    let status = refused(lab.subscribe(1));
    assert_eq!(status.code(), tonic::Code::OutOfRange);
    assert!(
        status.message().contains("follows 2 ranks")
            && status.message().contains("resubscribe from zero"),
        "{}",
        status.message()
    );
    assert_eq!(lab.relay.counts().out_of_range, 1);
    let mut stream = lab.subscribe(0).expect("every window");
    assert_eq!(
        tagged(&mut stream, 5).await,
        vec![
            (Some(0), 0),
            (Some(0), 1),
            (Some(0), 2),
            (Some(1), 0),
            (Some(1), 1)
        ]
    );
}

#[tokio::test]
async fn a_snapshot_stamps_each_rank_at_its_own_cursor() {
    let mut lab = start_rank_lab(2, 2).await;
    lab.prime().await;
    for seq in 1..=4 {
        lab.publish(0, seq, &store_payload(seq as f64, &[seq as i64 * 10], None))
            .await;
    }
    lab.publish(1, 1, &store_payload(1.0, &[100], None)).await;
    wait_relayed(&lab.relay, 7).await;

    let mut stream = lab.subscribe(0).expect("a snapshot");
    let first = read(&mut stream).await;
    let second = read(&mut stream).await;
    assert_eq!((first.dp_rank, first.sequence_number), (Some(0), 4));
    assert_eq!(
        first
            .snapshot
            .as_ref()
            .map(|chunk| (chunk.index, chunk.count)),
        Some((0, 2))
    );
    assert!(is_cleared(&first.events[0]));
    assert_eq!(
        stored_hashes(&first)
            .into_iter()
            .flat_map(|(_, hashes)| hashes)
            .collect::<Vec<_>>(),
        vec![1, 10, 20, 30, 40],
        "rank 0's live set, the rolled window included"
    );
    assert_eq!((second.dp_rank, second.sequence_number), (Some(1), 1));
    assert_eq!(
        second
            .snapshot
            .as_ref()
            .map(|chunk| (chunk.index, chunk.count)),
        Some((1, 2))
    );
    assert_eq!(
        stored_hashes(&second),
        vec![(None, vec![1]), (None, vec![100])]
    );

    lab.publish(0, 5, &store_payload(5.0, &[50], None)).await;
    lab.publish(1, 2, &store_payload(2.0, &[101], None)).await;
    let mut live = tagged(&mut stream, 2).await;
    live.sort_unstable();
    assert_eq!(live, vec![(Some(0), 5), (Some(1), 2)]);
    assert_eq!(lab.relay.counts().served_snapshots, 1);
}

#[tokio::test]
async fn a_restart_on_one_rank_clears_that_ranks_window_only() {
    let mut lab = start_rank_lab(2, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[2], Some(1))).await;
    lab.publish(1, 1, &store_payload(1.0, &[12], Some(1))).await;
    lab.publish(1, 2, &store_payload(2.0, &[13], Some(12)))
        .await;
    wait_relayed(&lab.relay, 5).await;
    let mut stream = lab.subscribe(0).expect("both windows");
    assert_eq!(tagged(&mut stream, 5).await.len(), 5);

    lab.publish(1, 0, &store_payload(9.0, &[99], None)).await;
    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(status.message().contains("restarted"));
    wait_relayed(&lab.relay, 6).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let mut fresh = lab.subscribe(0).expect("both windows again");
    assert_eq!(
        tagged(&mut fresh, 3).await,
        vec![(Some(0), 0), (Some(0), 1), (Some(1), 0)]
    );
    assert_eq!(lab.relay.live_ranks(), 2);
}

fn store_payload(ts: f64, hashes: &[i64], parent: Option<i64>) -> Vec<u8> {
    let tokens: Vec<u32> = (0..hashes.len() as u32 * 2).collect();
    let batch = serde_json::json!([ts, [{
        "type": "BlockStored",
        "block_hashes": hashes,
        "parent_block_hash": parent,
        "token_ids": tokens,
        "block_size": 2,
        "lora_id": null,
        "medium": "GPU",
    }], 0]);
    rmp_serde::to_vec_named(&batch).expect("encodes")
}

fn remove_payload(hashes: &[i64]) -> Vec<u8> {
    let batch = serde_json::json!([1700000003.0, [{
        "type": "BlockRemoved",
        "block_hashes": hashes,
        "medium": "GPU",
    }], 0]);
    rmp_serde::to_vec_named(&batch).expect("encodes")
}

fn is_cleared(event: &common::KvCacheEvent) -> bool {
    matches!(event.data, Some(kv_cache_event::Data::Cleared(_)))
}

fn stored_hashes(batch: &common::KvEventBatch) -> Vec<(Option<i64>, Vec<i64>)> {
    batch
        .events
        .iter()
        .filter_map(|event| match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => Some((
                stored.parent_block_hash,
                stored.blocks.iter().map(|block| block.block_hash).collect(),
            )),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn after_the_window_rolled_a_subscriber_without_a_cursor_gets_a_snapshot_then_live() {
    let mut lab = start_lab(3, false).await;
    lab.prime().await; // sequence 0: BATCH1, whose clear leaves nothing live
    lab.publish(1, &store_payload(1.0, &[10, 11], None)).await;
    lab.publish(2, &store_payload(2.0, &[12], Some(11))).await;
    lab.publish(3, &store_payload(3.0, &[20], None)).await;
    lab.publish(4, &remove_payload(&[20])).await;
    lab.publish(5, &store_payload(5.0, &[21, 22], None)).await;
    wait_relayed(&lab.relay, 6).await;
    let mut stream = lab.subscribe(0).expect("a snapshot");
    lab.publish(6, &store_payload(6.0, &[30], Some(22))).await;
    wait_relayed(&lab.relay, 7).await;
    let chunk = read(&mut stream).await;
    assert_eq!(chunk.sequence_number, 5, "stamped at the cut");
    assert_eq!(
        chunk.snapshot,
        Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 5,
            unknown_before: 0,
        })
    );
    assert_eq!(chunk.dp_rank, Some(0));
    assert!(is_cleared(&chunk.events[0]));
    assert_eq!(
        stored_hashes(&chunk),
        vec![(None, vec![10, 11, 12]), (None, vec![21, 22])],
        "the live set as the engine stored it, chains merged"
    );
    let live = read(&mut stream).await;
    assert_eq!((live.sequence_number, live.snapshot), (6, None));
    assert_eq!(stored_hashes(&live), vec![(Some(22), vec![30])]);
    lab.publish(7, &store_payload(7.0, &[31], Some(30))).await;
    assert_eq!(read(&mut stream).await.sequence_number, 7);
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.served_snapshots, counts.served_from_history),
        (1, 0)
    );
}

#[tokio::test]
async fn a_stale_cursor_below_the_window_is_refused_and_zero_gets_the_snapshot() {
    let mut lab = start_lab(2, false).await;
    lab.prime().await;
    for seq in 1..=4 {
        lab.publish(seq, &store_payload(seq as f64, &[seq as i64 * 10], None))
            .await;
    }
    wait_relayed(&lab.relay, 5).await;
    let status = refused(lab.subscribe(1));
    assert_eq!(status.code(), tonic::Code::OutOfRange);
    assert!(
        status
            .message()
            .contains("resubscribe from zero for a state snapshot"),
        "{}",
        status.message()
    );
    let mut stream = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut stream).await;
    assert_eq!(chunk.sequence_number, 4);
    assert_eq!(chunk.snapshot.as_ref().map(|chunk| chunk.blocks), Some(4));
    assert_eq!(
        stored_hashes(&chunk),
        vec![
            (None, vec![10]),
            (None, vec![20]),
            (None, vec![30]),
            (None, vec![40])
        ]
    );
    lab.publish(5, &store_payload(5.0, &[50], None)).await;
    assert_eq!(read(&mut stream).await.sequence_number, 5);
    let counts = lab.relay.counts();
    assert_eq!((counts.out_of_range, counts.served_snapshots), (1, 1));
}

fn synthetic_batch(seq: u64, blocks: i64) -> common::KvEventBatch {
    let first = seq as i64 * blocks + 1;
    common::KvEventBatch {
        sequence_number: seq,
        timestamp: 1.0,
        events: vec![common::KvCacheEvent {
            event_id: seq,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                blocks: (first..first + blocks)
                    .map(|hash| common::KvBlock {
                        block_hash: hash,
                        token_ids: (0..16).map(|i| hash as u32 ^ i).collect(),
                        block_size: 16,
                        ..Default::default()
                    })
                    .collect(),
                parent_block_hash: None,
                tier: Some(KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                ..Default::default()
            })),
        }],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    }
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("after the epoch")
        .as_secs_f64()
}

async fn publish_timed(
    lab: &mut Lab,
    sequences: std::ops::Range<u64>,
    live: &mut BoxStream<common::KvEventBatch>,
) -> Vec<f64> {
    let mut latencies = Vec::with_capacity((sequences.end - sequences.start) as usize);
    for seq in sequences {
        lab.publish(seq, &store_payload(unix_now(), &[-(seq as i64)], None))
            .await;
        let batch = read(live).await;
        assert_eq!(batch.sequence_number, seq);
        latencies.push((unix_now() - batch.timestamp) * 1e3);
    }
    latencies
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[expect(
    clippy::print_stderr,
    reason = "the measured pause is this test's report; read it with --nocapture"
)]
async fn a_676k_block_snapshot_is_cut_atomically_and_does_not_stall_the_live_stream() {
    const BATCHES: u64 = 10_564;
    const PER_BATCH: i64 = 64;
    let mut lab = start_lab(50, false).await;
    lab.relay
        .preload((0..BATCHES).map(|seq| synthetic_batch(seq, PER_BATCH)));
    let preloaded = BATCHES * PER_BATCH as u64;
    let last = BATCHES - 1;
    let mut live = lab.subscribe(last).expect("at the newest sequence");
    let next = last + 1;
    for _ in 0..250 {
        lab.publish(next, &store_payload(unix_now(), &[-1], None))
            .await;
        if lab.relay.counts().relayed > BATCHES {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(read(&mut live).await.sequence_number, next);
    let control = publish_timed(&mut lab, next + 1..next + 201, &mut live).await;

    let relay = Arc::clone(&lab.relay);
    let taking = tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let stream = relay.subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        });
        (stream, started.elapsed())
    });
    let during = publish_timed(&mut lab, next + 201..next + 1_201, &mut live).await;
    let (snapshot, subscribe_took) = taking.await.expect("the subscribe call ran");
    let mut snapshot = snapshot.expect("a snapshot");
    let max = |values: &[f64]| values.iter().copied().fold(0.0f64, f64::max);
    let median = |values: &[f64]| {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    };
    eprintln!(
        "676k snapshot: subscribe call (lock held for the collection) {subscribe_took:?}; \
         live latency ms: control median {:.3} max {:.3}, during median {:.3} max {:.3}",
        median(&control),
        max(&control),
        median(&during),
        max(&during)
    );
    assert!(
        subscribe_took < Duration::from_secs(2),
        "{subscribe_took:?}"
    );
    assert!(
        max(&during) < 2_000.0,
        "a live batch waited {:.1} ms on the snapshot",
        max(&during)
    );

    let mut chunks = Vec::new();
    let first_live = loop {
        let batch = read(&mut snapshot).await;
        if batch.snapshot.is_none() {
            break batch;
        }
        chunks.push(batch);
    };
    let through = chunks.last().expect("chunks").sequence_number;
    assert!(
        (next..next + 1_201).contains(&through),
        "the cut fell inside the timed publishes: {through}"
    );
    let blocks_at_cut = preloaded + (through - last);
    let count = u32::try_from(chunks.len()).unwrap();
    assert_eq!(
        count as usize,
        (blocks_at_cut as usize).div_ceil(CHUNK_BLOCKS)
    );
    for (index, chunk) in chunks.iter().enumerate() {
        assert_eq!(
            chunk.sequence_number,
            through + 1 - u64::from(count) + index as u64,
            "stamps are consecutive up to the cut"
        );
        let marker = chunk.snapshot.as_ref().unwrap();
        assert_eq!((marker.index, marker.count), (index as u32, count));
        assert_eq!(marker.blocks, blocks_at_cut);
    }
    assert!(is_cleared(&chunks[0].events[0]));
    let emitted: usize = chunks
        .iter()
        .map(|chunk| {
            stored_hashes(chunk)
                .iter()
                .map(|(_, hashes)| hashes.len())
                .sum::<usize>()
        })
        .sum();
    assert_eq!(emitted as u64, blocks_at_cut);
    assert_eq!(
        first_live.sequence_number,
        through + 1,
        "live continues right after the cut"
    );
    let mut expected = through + 2;
    while expected < next + 1_201 {
        assert_eq!(read(&mut snapshot).await.sequence_number, expected);
        expected += 1;
    }
}

fn ranked_batches(
    ranks: i32,
    batches: u64,
    per_batch: i64,
) -> impl Iterator<Item = common::KvEventBatch> {
    (1..=batches).flat_map(move |seq| {
        (0..ranks).map(move |rank| common::KvEventBatch {
            dp_rank: Some(rank),
            ..synthetic_batch(seq, per_batch)
        })
    })
}

async fn snapshot_then_live(
    stream: &mut BoxStream<common::KvEventBatch>,
    live: usize,
) -> (BTreeMap<Option<i32>, u64>, u64, Vec<(Option<i32>, u64)>) {
    let mut cut = BTreeMap::new();
    let mut blocks = None;
    let first_live = loop {
        let batch = read(stream).await;
        let Some(marker) = batch.snapshot else {
            break batch;
        };
        assert_eq!(*blocks.get_or_insert(marker.blocks), marker.blocks);
        cut.insert(batch.dp_rank, batch.sequence_number);
        if marker.index + 1 == marker.count {
            break read(stream).await;
        }
    };
    let mut after = vec![(first_live.dp_rank, first_live.sequence_number)];
    after.extend(tagged(stream, live - 1).await);
    after.sort_unstable();
    assert!(
        timeout(Duration::from_millis(200), stream.next())
            .await
            .is_err(),
        "nothing more than the live batches"
    );
    (cut, blocks.unwrap_or_default(), after)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[expect(
    clippy::print_stderr,
    reason = "the measured stalls are this test's report; read them with --nocapture"
)]
async fn concurrent_subscribers_from_zero_share_one_snapshot_built_off_the_runtime() {
    const RANKS: i32 = 4;
    const BATCHES: u64 = 1_000;
    const PER_BATCH: i64 = 64;
    const SUBSCRIBERS: usize = 16;
    let mut lab = start_rank_lab(RANKS, 50).await;
    lab.prime_then_preload(ranked_batches(RANKS, BATCHES, PER_BATCH))
        .await;
    let per_rank = 1 + BATCHES * PER_BATCH as u64;

    let stop = Arc::new(AtomicBool::new(false));
    let worst_tick = Arc::new(AtomicU64::new(0));
    #[expect(
        clippy::disallowed_methods,
        reason = "the probe is stopped and awaited below"
    )]
    let probe = tokio::spawn({
        let (stop, worst_tick) = (Arc::clone(&stop), Arc::clone(&worst_tick));
        async move {
            while !stop.load(Ordering::Relaxed) {
                let started = Instant::now();
                tokio::time::sleep(Duration::from_millis(1)).await;
                let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                worst_tick.fetch_max(micros, Ordering::Relaxed);
            }
        }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let calls: Vec<_> = (0..SUBSCRIBERS)
        .map(|_| {
            let relay = Arc::clone(&lab.relay);
            #[expect(
                clippy::disallowed_methods,
                reason = "each subscribe call runs on a runtime worker as the RPC does; awaited below"
            )]
            tokio::spawn(async move {
                let started = Instant::now();
                let stream = relay.subscribe(common::SubscribeKvEventsRequest {
                    start_sequence_number: 0,
                    load_records_before_first_batch: false,
                    loads_only: false,
                    content_hashes_only: false,
                    publisher_incarnation: 0,
                });
                (stream.expect("a snapshot"), started.elapsed())
            })
        })
        .collect();
    let mut streams = Vec::new();
    let mut slowest_call = Duration::ZERO;
    for call in calls {
        let (stream, took) = call.await.expect("the subscribe call ran");
        slowest_call = slowest_call.max(took);
        streams.push(stream);
    }
    let mut firsts = Vec::new();
    for stream in &mut streams {
        firsts.push(read(stream).await);
    }
    stop.store(true, Ordering::Relaxed);
    probe.await.expect("the probe ran");
    let worst_tick = Duration::from_micros(worst_tick.load(Ordering::Relaxed));
    eprintln!(
        "{SUBSCRIBERS} subscribers over {} blocks: slowest subscribe call {slowest_call:?}, \
         worst runtime tick {worst_tick:?}",
        per_rank * RANKS as u64
    );
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.served_snapshots, counts.snapshots_built),
        (SUBSCRIBERS as u64, 1),
        "{counts:?}"
    );
    assert!(
        slowest_call < Duration::from_millis(250),
        "{slowest_call:?}"
    );
    assert!(worst_tick < Duration::from_millis(250), "{worst_tick:?}");

    for seq in BATCHES + 1..=BATCHES + 20 {
        lab.publish(0, seq, &store_payload(seq as f64, &[-(seq as i64)], None))
            .await;
    }
    for seq in BATCHES + 1..=BATCHES + 5 {
        lab.publish(1, seq, &store_payload(seq as f64, &[-(seq as i64)], None))
            .await;
    }
    let mut expected: Vec<_> = (BATCHES + 1..=BATCHES + 20)
        .map(|seq| (Some(0), seq))
        .chain((BATCHES + 1..=BATCHES + 5).map(|seq| (Some(1), seq)))
        .collect();
    expected.sort_unstable();
    let cut: BTreeMap<_, _> = (0..RANKS).map(|rank| (Some(rank), BATCHES)).collect();
    for (stream, first) in streams.iter_mut().zip(firsts) {
        assert_eq!(first.snapshot.as_ref().map(|marker| marker.index), Some(0));
        let (mut seen, blocks, after) = snapshot_then_live(stream, expected.len()).await;
        seen.entry(first.dp_rank).or_insert(first.sequence_number);
        assert_eq!(seen, cut);
        assert_eq!(blocks, per_rank * RANKS as u64);
        assert_eq!(after, expected, "every live batch after the cut, once");
    }
}

#[tokio::test]
async fn a_late_subscriber_joins_the_snapshot_and_gets_the_windows_since_its_cut() {
    let mut lab = start_rank_lab(2, 50).await;
    lab.prime_then_preload(ranked_batches(2, 100, 4)).await;
    let mut first = lab.subscribe(0).expect("a snapshot");
    for seq in 101..=105 {
        lab.publish(0, seq, &store_payload(seq as f64, &[-(seq as i64)], None))
            .await;
    }
    lab.publish(1, 101, &store_payload(101.0, &[-101], None))
        .await;
    wait_relayed(&lab.relay, 2 + 200 + 6).await;
    let mut late = lab.subscribe(0).expect("the same snapshot");
    let held = lab.subscribe(0).expect("the same snapshot");
    let counts = lab.relay.counts();
    assert_eq!((counts.served_snapshots, counts.snapshots_built), (3, 1));

    let since: Vec<_> = (101..=105)
        .map(|seq| (Some(0), seq))
        .chain([(Some(1), 101)])
        .collect();
    let cut = BTreeMap::from([(Some(0), 100), (Some(1), 100)]);
    for stream in [&mut first, &mut late] {
        let (seen, blocks, after) = snapshot_then_live(stream, since.len()).await;
        assert_eq!(seen, cut);
        assert_eq!(blocks, 2 * (1 + 100 * 4));
        assert_eq!(after, since);
    }
    lab.publish(0, 106, &store_payload(106.0, &[-106], None))
        .await;
    for stream in [&mut first, &mut late] {
        assert_eq!(tagged(stream, 1).await, vec![(Some(0), 106)]);
    }

    for seq in 107..=170 {
        lab.publish(0, seq, &store_payload(seq as f64, &[-(seq as i64)], None))
            .await;
    }
    wait_relayed(&lab.relay, 2 + 200 + 7 + 64).await;
    assert!(
        lab.relay.shared.global().snapshot_build.strong_count() > 0,
        "the build is still held, so only the window keeps the third out"
    );
    let mut third = lab.subscribe(0).expect("a fresh snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    drop(held);
    let first_chunk = read(&mut third).await;
    assert_eq!(
        (first_chunk.dp_rank, first_chunk.sequence_number),
        (Some(0), 170)
    );
}

#[tokio::test]
async fn the_windows_since_a_snapshots_cut_are_marked_replayed() {
    let mut lab = start_rank_lab(2, 50).await;
    lab.prime_then_preload(ranked_batches(2, 100, 4)).await;
    let mut first = lab.subscribe(0).expect("a snapshot");
    for seq in 101..=102 {
        lab.publish(0, seq, &store_payload(seq as f64, &[-(seq as i64)], None))
            .await;
    }
    wait_relayed(&lab.relay, 2 + 200 + 2).await;
    let mut late = lab.subscribe(0).expect("the same snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 1);

    loop {
        let batch = read(&mut first).await;
        assert!(!batch.replayed, "a chunk carries its own marker");
        let chunk = batch.snapshot.expect("a chunk");
        if chunk.index + 1 == chunk.count {
            break;
        }
    }
    // Relayed after `first` finished its chunks and after `late` joined, before `late`'s last chunk.
    lab.publish(0, 103, &store_payload(103.0, &[-103], None))
        .await;
    wait_relayed(&lab.relay, 2 + 200 + 3).await;
    loop {
        let batch = read(&mut late).await;
        assert!(!batch.replayed, "a chunk carries its own marker");
        let chunk = batch.snapshot.expect("a chunk");
        if chunk.index + 1 == chunk.count {
            break;
        }
    }
    lab.publish(0, 104, &store_payload(104.0, &[-104], None))
        .await;
    wait_relayed(&lab.relay, 2 + 200 + 4).await;

    assert_eq!(
        marks(&mut first, 4).await,
        [(101, true), (102, true), (103, false), (104, false)]
    );
    assert_eq!(
        marks(&mut late, 4).await,
        [(101, true), (102, true), (103, true), (104, false)]
    );
}

#[tokio::test]
async fn a_snapshot_starter_marks_batches_relayed_during_build_and_drain_without_affecting_live_subscribers(
) {
    let mut lab = start_rank_lab(2, 4).await;
    lab.prime_then_preload(ranked_batches(2, 2, 4)).await;
    let mut live = lab.subscribe(0).expect("history then live");
    for _ in 0..6 {
        assert!(read(&mut live).await.replayed);
    }
    let mut relayed = 6;
    for seq in 3..=6 {
        for rank in 0..2 {
            lab.publish(
                rank,
                seq,
                &store_payload(seq as f64, &[-(seq as i64) - rank as i64 * 100], None),
            )
            .await;
            relayed += 1;
            wait_relayed(&lab.relay, relayed).await;
            let got = read(&mut live).await;
            assert_eq!(
                (got.dp_rank, got.sequence_number, got.replayed),
                (Some(rank as i32), seq, false)
            );
        }
    }

    let mut starter = lab.subscribe(0).expect("a snapshot");
    assert_eq!(lab.relay.counts().served_snapshots, 1);

    for (rank, seq) in [(0, 7), (1, 7)] {
        lab.publish(
            rank,
            seq,
            &store_payload(seq as f64, &[-(seq as i64) - rank as i64 * 100], None),
        )
        .await;
        relayed += 1;
        wait_relayed(&lab.relay, relayed).await;
        let got = read(&mut live).await;
        assert_eq!(
            (got.dp_rank, got.sequence_number, got.replayed),
            (Some(rank as i32), seq, false),
            "a concurrent live subscriber stays unmarked while another subscriber builds a snapshot"
        );
    }

    let first_chunk = read(&mut starter).await;
    assert!(!first_chunk.replayed);
    let first_marker = first_chunk.snapshot.expect("first snapshot chunk");
    assert_eq!(first_marker.index, 0);
    assert!(
        first_marker.count >= 2,
        "two ranks produce at least two chunks"
    );

    // Published while starter is mid-drain, before its last chunk is served.
    lab.publish(0, 8, &store_payload(8.0, &[-8], None)).await;
    relayed += 1;
    wait_relayed(&lab.relay, relayed).await;
    let mid_live = read(&mut live).await;
    assert_eq!(
        (
            mid_live.dp_rank,
            mid_live.sequence_number,
            mid_live.replayed
        ),
        (Some(0), 8, false)
    );

    loop {
        let batch = read(&mut starter).await;
        assert!(!batch.replayed);
        let marker = batch.snapshot.expect("remaining snapshot chunk");
        if marker.index + 1 == marker.count {
            break;
        }
    }

    for (rank, seq) in [(0, 9), (1, 8)] {
        lab.publish(
            rank,
            seq,
            &store_payload(seq as f64, &[-(seq as i64) - rank as i64 * 100], None),
        )
        .await;
        relayed += 1;
        wait_relayed(&lab.relay, relayed).await;
        let got = read(&mut live).await;
        assert_eq!(
            (got.dp_rank, got.sequence_number, got.replayed),
            (Some(rank as i32), seq, false)
        );
    }

    let mut starter_seen = Vec::with_capacity(5);
    for _ in 0..5 {
        let batch = read(&mut starter).await;
        starter_seen.push((batch.dp_rank, batch.sequence_number, batch.replayed));
    }
    assert_eq!(
        starter_seen,
        vec![
            (Some(0), 7, true),
            (Some(1), 7, true),
            (Some(0), 8, true),
            (Some(0), 9, false),
            (Some(1), 8, false),
        ]
    );
}

#[tokio::test]
async fn a_publisher_restart_during_a_snapshot_marks_pre_restart_batches_replayed_ahead_of_data_loss(
) {
    let mut lab = start_rank_lab(2, 50).await;
    lab.prime_then_preload(ranked_batches(2, 100, 4)).await;
    let mut starter = lab.subscribe(0).expect("a snapshot");
    let mut relayed = 2 + 200;
    for (rank, seq) in [(0, 101), (0, 102), (1, 101)] {
        lab.publish(
            rank,
            seq,
            &store_payload(seq as f64, &[-(seq as i64) - rank as i64 * 1_000], None),
        )
        .await;
        relayed += 1;
        wait_relayed(&lab.relay, relayed).await;
    }
    for seq in 0..=1 {
        lab.publish(
            0,
            seq,
            &store_payload((200 + seq) as f64, &[seq as i64 + 10], None),
        )
        .await;
        relayed += 1;
        wait_relayed(&lab.relay, relayed).await;
    }
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    loop {
        let batch = read(&mut starter).await;
        assert!(!batch.replayed);
        let marker = batch.snapshot.expect("a chunk");
        if marker.index + 1 == marker.count {
            break;
        }
    }
    let mut seen = Vec::with_capacity(3);
    for _ in 0..3 {
        let batch = read(&mut starter).await;
        seen.push((batch.dp_rank, batch.sequence_number, batch.replayed));
    }
    assert_eq!(
        seen,
        vec![
            (Some(0), 101, true),
            (Some(0), 102, true),
            (Some(1), 101, true)
        ]
    );
    let status = read_error(&mut starter).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    read_end(&mut starter).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_publisher_restart_broadcasts_before_releasing_the_generation_lock() {
    let mut lab = start_rank_lab(2, 50).await;
    lab.prime_then_preload(ranked_batches(2, 100, 4)).await;
    let mut starter = lab.subscribe(0).expect("a snapshot");
    let first_chunk = read(&mut starter).await;
    assert!(!first_chunk.replayed);
    let first_marker = first_chunk.snapshot.expect("first snapshot chunk");
    assert!(
        first_marker.count >= 2,
        "two ranks produce at least two chunks"
    );
    let mut probe = lab.relay.live.subscribe();

    let (locked_tx, locked_rx) = oneshot::channel();
    let shared = Arc::clone(&lab.relay.shared);
    let live = lab.relay.live.clone();
    let holder = std::thread::spawn(move || {
        let mut r1 = shared.rank(1);
        let _ = locked_tx.send(());
        let deadline = Instant::now() + Duration::from_secs(5);
        let generation = loop {
            let current = shared
                .global
                .0
                .try_lock()
                .map_or(0, |global| global.generation);
            if current != 0 || Instant::now() >= deadline {
                break current;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        if generation != 1 {
            return (generation, false);
        }
        let saw_restart = matches!(probe.try_recv(), Ok(Live::Restart { generation: 1 }));
        let batch = common::KvEventBatch {
            dp_rank: Some(1),
            ..synthetic_batch(101, 1)
        };
        let encoded = EncodedBatch::new(&batch);
        r1.history.push(101, encoded.clone());
        r1.cursor = Some(101);
        r1.state.apply(&batch);
        let _ = live.send(Live::Batch(encoded));
        (generation, saw_restart)
    });
    locked_rx.await.expect("rank 1 locked");

    lab.publish(0, 0, &store_payload(200.0, &[10], None)).await;
    let (generation, saw_restart) =
        tokio::task::spawn_blocking(move || holder.join().expect("rank 1 holder finishes"))
            .await
            .expect("join holder");
    assert_eq!(generation, 1, "restart did not advance generation");

    loop {
        let batch = read(&mut starter).await;
        assert!(!batch.replayed);
        let marker = batch.snapshot.expect("a chunk");
        if marker.index + 1 == marker.count {
            break;
        }
    }
    let status = read_error(&mut starter).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    read_end(&mut starter).await;
    assert!(
        saw_restart,
        "Live::Restart must be broadcast before releasing the generation lock"
    );
}

#[tokio::test]
async fn a_lag_refill_spanning_the_end_of_a_snapshot_marks_batches_through_the_last_chunk_only() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(2));
    let lab = start_rank_lab(2, 50).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    lab.relay.preload(ranked_batches(2, 100, 4));
    let mut starter = lab.subscribe(0).expect("a snapshot");

    for (rank, seq) in [(0, 101), (0, 102), (0, 103), (1, 101), (1, 102)] {
        emit_batch(
            &lab.relay,
            &common::KvEventBatch {
                dp_rank: Some(rank),
                ..synthetic_batch(seq, 1)
            },
        );
    }

    loop {
        let batch = read(&mut starter).await;
        assert!(!batch.replayed);
        let marker = batch.snapshot.expect("a chunk");
        if marker.index + 1 == marker.count {
            break;
        }
    }

    for (rank, seq, replayed) in [
        (0, 104, false),
        (0, 105, false),
        (0, 106, true),
        (1, 103, false),
        (1, 104, false),
    ] {
        emit_batch(
            &lab.relay,
            &common::KvEventBatch {
                dp_rank: Some(rank),
                replayed,
                ..synthetic_batch(seq, 1)
            },
        );
    }

    let mut seen = Vec::with_capacity(10);
    for _ in 0..10 {
        let batch = read(&mut starter).await;
        seen.push((batch.dp_rank, batch.sequence_number, batch.replayed));
    }
    assert_eq!(
        seen,
        vec![
            (Some(0), 101, true),
            (Some(0), 102, true),
            (Some(0), 103, true),
            (Some(0), 104, false),
            (Some(0), 105, false),
            (Some(0), 106, true),
            (Some(1), 101, true),
            (Some(1), 102, true),
            (Some(1), 103, false),
            (Some(1), 104, false),
        ]
    );
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
    assert!(futures::poll!(starter.next()).is_pending());

    emit_batch(
        &lab.relay,
        &common::KvEventBatch {
            dp_rank: Some(0),
            ..synthetic_batch(107, 1)
        },
    );
    let live = read(&mut starter).await;
    assert_eq!(
        (live.dp_rank, live.sequence_number, live.replayed),
        (Some(0), 107, false)
    );
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
}

#[tokio::test]
async fn a_rank_absent_from_the_snapshot_cut_marks_batches_relayed_before_the_last_chunk_only() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload((1..=100).map(|seq| common::KvEventBatch {
        dp_rank: Some(0),
        ..synthetic_batch(seq, 4)
    }));
    let mut starter = lab.subscribe(0).expect("a snapshot");
    emit_batch(
        &lab.relay,
        &common::KvEventBatch {
            dp_rank: Some(1),
            ..synthetic_batch(0, 1)
        },
    );
    loop {
        let batch = read(&mut starter).await;
        assert!(!batch.replayed);
        let marker = batch.snapshot.expect("a chunk");
        if marker.index + 1 == marker.count {
            break;
        }
    }
    emit_batch(
        &lab.relay,
        &common::KvEventBatch {
            dp_rank: Some(1),
            ..synthetic_batch(1, 1)
        },
    );
    let first = read(&mut starter).await;
    let second = read(&mut starter).await;
    assert_eq!(
        [
            (first.dp_rank, first.sequence_number, first.replayed),
            (second.dp_rank, second.sequence_number, second.replayed),
        ],
        [(Some(1), 0, true), (Some(1), 1, false)]
    );
}

#[tokio::test]
async fn a_lost_sequence_at_the_snapshot_drain_cursor_does_not_mark_the_next_live_batch() {
    let lab = start_rank_lab(1, 50).await;
    lab.relay.preload(ranked_batches(1, 100, 4));
    let mut starter = lab.subscribe(0).expect("a snapshot");
    emit_batch(
        &lab.relay,
        &common::KvEventBatch {
            dp_rank: Some(0),
            ..synthetic_batch(101, 1)
        },
    );
    {
        let mut global = lab.relay.shared.global();
        let mut record = lab.relay.shared.rank(0);
        global.lose_range(&mut record, Some(0), 102, 103);
    }
    loop {
        let batch = read(&mut starter).await;
        assert!(!batch.replayed);
        let marker = batch.snapshot.expect("a chunk");
        if marker.index + 1 == marker.count {
            break;
        }
    }
    emit_batch(
        &lab.relay,
        &common::KvEventBatch {
            dp_rank: Some(0),
            ..synthetic_batch(104, 1)
        },
    );
    assert_eq!(marks(&mut starter, 2).await, [(101, true), (104, false)]);
}

#[tokio::test]
async fn a_lost_sequence_overshoot_on_one_rank_keeps_other_ranks_drain_marks() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(2));
    let lab = start_rank_lab(2, 50).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    lab.relay.preload(ranked_batches(2, 100, 4));
    let mut starter = lab.subscribe(0).expect("a snapshot");

    emit_batch(
        &lab.relay,
        &common::KvEventBatch {
            dp_rank: Some(0),
            ..synthetic_batch(101, 1)
        },
    );
    {
        let mut global = lab.relay.shared.global();
        let mut record = lab.relay.shared.rank(0);
        global.lose_range(&mut record, Some(0), 102, 103);
    }
    for seq in 101..=102 {
        emit_batch(
            &lab.relay,
            &common::KvEventBatch {
                dp_rank: Some(1),
                ..synthetic_batch(seq, 1)
            },
        );
    }
    loop {
        let batch = read(&mut starter).await;
        assert!(!batch.replayed);
        let marker = batch.snapshot.expect("a chunk");
        if marker.index + 1 == marker.count {
            break;
        }
    }
    for (rank, seq) in [(0, 104), (1, 103)] {
        emit_batch(
            &lab.relay,
            &common::KvEventBatch {
                dp_rank: Some(rank),
                ..synthetic_batch(seq, 1)
            },
        );
    }

    let mut seen = Vec::with_capacity(5);
    for _ in 0..5 {
        let batch = read(&mut starter).await;
        seen.push((batch.dp_rank, batch.sequence_number, batch.replayed));
    }
    assert_eq!(
        seen,
        vec![
            (Some(0), 101, true),
            (Some(0), 104, false),
            (Some(1), 101, true),
            (Some(1), 102, true),
            (Some(1), 103, false),
        ]
    );
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
}

/// A subscriber that goes away before its snapshot is ready leaves no work
/// behind: the build stops (at its next step, or once its copy completes if
/// it got that far first), the state keeps nothing for it, and the next
/// subscriber gets a whole snapshot of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_nobody_waits_for_any_more_is_dropped() {
    let mut lab = start_rank_lab(2, 50).await;
    lab.prime_then_preload(ranked_batches(2, 4_000, 64)).await;
    drop(lab.subscribe(0).expect("a snapshot"));
    let mut released = false;
    for _ in 0..250 {
        released = lab.relay.shared.global().snapshot_build.strong_count() == 0
            && lab.relay.shared.copies_in_flight() == 0;
        if released {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(released, "the build was never released");
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.snapshots_built, counts.snapshots_failed),
        (1, 0),
        "{counts:?}"
    );
    assert_eq!(counts.snapshots_abandoned, 1, "{counts:?}");

    let mut stream = lab.subscribe(0).expect("a snapshot");
    lab.publish(0, 4_001, &store_payload(1.0, &[-1], None))
        .await;
    let (cut, blocks, after) = snapshot_then_live(&mut stream, 1).await;
    assert_eq!(cut, BTreeMap::from([(Some(0), 4_000), (Some(1), 4_000)]));
    assert_eq!(blocks, 2 * (1 + 4_000 * 64));
    assert_eq!(after, vec![(Some(0), 4_001)]);
    assert_eq!(lab.relay.counts().snapshots_built, 2);
}

#[tokio::test]
async fn a_build_nobody_waits_for_stops_before_its_first_step() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let pending = {
        let mut shared = lab.relay.shared.lock_all();
        let (done, built) = watch::channel(None);
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::new(),
            generation: shared.generation,
            timestamp: 0.0,
            built,
        });
        PendingCopy {
            shared: Arc::clone(&lab.relay.shared),
            copies: shared.begin_snapshots(),
            build: Arc::downgrade(&build),
            done,
            endpoint: "test".to_string(),
            oldest: None,
            holes: 0,
            unknown_before: 0,
        }
    };
    pending.run();
    assert_eq!(lab.relay.counts().snapshots_abandoned, 1);
    assert_eq!(lab.relay.shared.copies_in_flight(), 0);
}

#[tokio::test]
async fn a_build_whose_subscribers_leave_as_its_copy_completes_counts_as_abandoned() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let (build, pending) = {
        let mut shared = lab.relay.shared.lock_all();
        let (done, built) = watch::channel(None);
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::new(),
            generation: shared.generation,
            timestamp: 0.0,
            built,
        });
        let pending = PendingCopy {
            shared: Arc::clone(&lab.relay.shared),
            copies: shared.begin_snapshots(),
            build: Arc::downgrade(&build),
            done,
            endpoint: "test".to_string(),
            oldest: None,
            holes: 0,
            unknown_before: 0,
        };
        (build, pending)
    };
    SNAPSHOT_COPIED_FOR_TEST
        .with(|copied| *copied.borrow_mut() = Some(Box::new(move || drop(build))));
    pending.run();
    let counts = lab.relay.counts();
    assert_eq!(counts.snapshots_abandoned, 1, "{counts:?}");
    assert_eq!(lab.relay.shared.copies_in_flight(), 0);
}

#[tokio::test]
async fn a_snapshot_build_that_panics_ends_its_subscribers_and_is_not_joined() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let (build, pending) = {
        let mut shared = lab.relay.shared.lock_all();
        let (done, built) = watch::channel(None);
        let cut = RankCut {
            through: 100,
            unknown_before: 0,
        };
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::from([(Some(0), cut), (Some(1), cut)]),
            generation: shared.generation,
            timestamp: 0.0,
            built,
        });
        shared.snapshot_build = Arc::downgrade(&build);
        let pending = PendingCopy {
            shared: Arc::clone(&lab.relay.shared),
            copies: shared.begin_snapshots(),
            build: Arc::downgrade(&build),
            done,
            endpoint: "test".to_string(),
            oldest: None,
            holes: 0,
            unknown_before: 0,
        };
        (build, pending)
    };
    let mut joined = lab.subscribe(0).expect("joins the build in flight");
    let held = lab.subscribe(0).expect("joins the build in flight");
    assert_eq!(lab.relay.counts().snapshots_built, 0);
    drop(build);
    SNAPSHOT_BUILD_PANIC_FOR_TEST.with(|reason| reason.set(Some("an injected panic")));
    pending.run();
    SNAPSHOT_BUILD_PANIC_FOR_TEST.with(|reason| reason.set(None));
    let status = timeout(Duration::from_secs(5), joined.next())
        .await
        .expect("the build's outcome in time")
        .expect("stream open")
        .expect_err("the build failed");
    assert_eq!(status.code(), tonic::Code::Internal);
    assert!(status.message().contains("an injected panic"), "{status}");
    assert!(joined.next().await.is_none(), "the stream ends");
    assert_eq!(lab.relay.counts().snapshots_failed, 1);
    assert_eq!(lab.relay.shared.copies_in_flight(), 0);

    let mut next = lab.subscribe(0).expect("a snapshot of its own");
    assert_eq!(lab.relay.counts().snapshots_built, 1);
    let mut cut = BTreeMap::new();
    loop {
        let chunk = read(&mut next).await;
        let marker = chunk.snapshot.expect("a chunk");
        cut.insert(chunk.dp_rank, chunk.sequence_number);
        if marker.index + 1 == marker.count {
            break;
        }
    }
    assert_eq!(cut, BTreeMap::from([(Some(0), 100), (Some(1), 100)]));
    drop(held);
}

#[tokio::test]
async fn a_rank_whose_unknown_count_settled_since_the_cut_starts_a_new_snapshot() {
    let mut lab = start_rank_lab(2, 50).await;
    lab.prime_then_preload(ranked_batches(2, 100, 4)).await;
    let held = lab.subscribe(0).expect("a snapshot");
    {
        let mut record = lab.relay.shared.rank(0);
        record.unknown_before = 7;
    }
    let _fresh = lab.subscribe(0).expect("a snapshot of its own");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    drop(held);
}

#[tokio::test]
async fn a_restart_since_the_cut_starts_a_new_snapshot() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let _first = lab.subscribe(0).expect("a snapshot");
    lab.relay.shared.restart_rank(&lab.relay.live, 1, Some(1));
    lab.relay.preload((0..=110).map(|seq| common::KvEventBatch {
        dp_rank: Some(1),
        ..synthetic_batch(seq, 1)
    }));
    let mut second = lab.subscribe(0).expect("a snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    let mut cut = BTreeMap::new();
    loop {
        let chunk = read(&mut second).await;
        let marker = chunk.snapshot.expect("a chunk");
        cut.insert(chunk.dp_rank, chunk.sequence_number);
        if marker.index + 1 == marker.count {
            break;
        }
    }
    assert_eq!(cut, BTreeMap::from([(Some(0), 100), (Some(1), 110)]));
}

#[tokio::test]
async fn a_snapshot_subscriber_that_falls_behind_is_refilled_from_its_cut() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let lab = start_rank_lab(2, 50).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    lab.relay.preload(ranked_batches(2, 100, 4));
    let mut stream = lab.subscribe(0).expect("a snapshot");
    for batch in ranked_batches(2, 110, 1).skip(200) {
        emit_batch(&lab.relay, &batch);
    }
    let mut expected: Vec<_> = (101..=110)
        .flat_map(|seq| [(Some(0), seq), (Some(1), seq)])
        .collect();
    expected.sort_unstable();
    let (cut, _, after) = snapshot_then_live(&mut stream, expected.len()).await;
    assert_eq!(cut, BTreeMap::from([(Some(0), 100), (Some(1), 100)]));
    assert_eq!(after, expected);
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
}

/// While a 2M-block snapshot is copied, another taker of the relay's lock (a
/// publisher task admitting a batch, a joining subscribe call) waits about
/// one copy step for it, not the whole copy: the copy holds the lock one
/// step at a time (a single hold waits 61-100 ms). It does not pin the fair
/// handoff between steps: parking_lot's eventual fairness bounds the wait
/// without it. Of three builds, the median's worst wait stays under 25 ms
/// (50 in a debug build), so one descheduled prober on a loaded runner does
/// not fail it. Linux only, where its bounds were measured.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[expect(
    clippy::print_stderr,
    reason = "the measured wait is this test's report; read it with --nocapture"
)]
async fn a_snapshot_copy_holds_the_relay_lock_one_step_at_a_time() {
    const RANKS: i32 = 4;
    const BATCHES: u64 = 8_000;
    const PER_BATCH: i64 = 64;
    const BUILDS: usize = 3;
    let lab = start_rank_lab(RANKS, 50).await;
    lab.relay.preload(ranked_batches(RANKS, BATCHES, PER_BATCH));
    for r in 0..RANKS as usize {
        assert!(
            lab.relay.shared.rank(r).state.blocks() > 0,
            "rank {r} must be populated before probing"
        );
    }
    let stop = Arc::new(AtomicBool::new(false));
    let worst_us = Arc::new(AtomicU64::new(0));
    let prober = std::thread::spawn({
        let (shared, stop, worst_us) = (
            Arc::clone(&lab.relay.shared),
            Arc::clone(&stop),
            Arc::clone(&worst_us),
        );
        move || {
            let mut taken = 0u32;
            while !stop.load(Ordering::Relaxed) {
                for r in 0..RANKS as usize {
                    let started = Instant::now();
                    drop(shared.rank(r));
                    let waited = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                    worst_us.fetch_max(waited, Ordering::Relaxed);
                    taken += 1;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            taken
        }
    });
    let mut worst = Vec::with_capacity(BUILDS);
    for _ in 0..BUILDS {
        worst_us.store(0, Ordering::Relaxed);
        let started = Instant::now();
        let mut stream = lab.subscribe(0).expect("a snapshot");
        let first = timeout(Duration::from_secs(60), stream.next())
            .await
            .expect("the snapshot in time")
            .expect("stream open")
            .expect("a chunk");
        assert_eq!(first.snapshot.map(|marker| marker.index), Some(0));
        let waited = Duration::from_micros(worst_us.load(Ordering::Relaxed));
        eprintln!(
            "{} blocks built in {:?}: worst wait for the relay lock {waited:?}",
            RANKS as u64 * BATCHES * PER_BATCH as u64,
            started.elapsed()
        );
        worst.push(waited);
    }
    stop.store(true, Ordering::Relaxed);
    let taken = prober.join().expect("the prober ran");
    assert_eq!(lab.relay.counts().snapshots_built, BUILDS as u64);
    worst.sort_unstable();
    let bound = Duration::from_millis(if cfg!(debug_assertions) { 50 } else { 25 });
    assert!(worst[BUILDS / 2] < bound, "{worst:?} over {taken} takes");
}

#[tokio::test]
async fn the_relays_wire_counts_follow_the_normalizer() {
    let mut lab = start_lab(8, false).await;
    assert_eq!(lab.relay.wire_counts(), WireCounts::default());
    lab.prime().await;
    lab.publish(1, &golden::bytes(golden::BATCH2)).await;
    wait_relayed(&lab.relay, 2).await;
    let wire = lab.relay.wire_counts();
    assert!(
        wire.forwarded_stored + wire.forwarded_removed + wire.forwarded_cleared > 0,
        "{wire:?}"
    );
    assert_eq!(
        wire.hash_checked, 0,
        "the check is off unless the environment asks"
    );
    assert_eq!(wire.window_only_stores, 0);
}

#[tokio::test]
async fn no_heartbeat_goes_out_before_the_streams_first_batch() {
    let loads = StubLoads::new(2, 0);
    let mut lab = start_lab_with_loads_at(
        Arc::clone(&loads),
        Duration::from_millis(20),
        Duration::from_millis(60),
        Duration::from_millis(100),
        false,
    )
    .await;
    let mut stream = lab.subscribe(0).expect("live from the start");
    loads.set(5, 1);
    assert!(
        timeout(Duration::from_millis(300), stream.next())
            .await
            .is_err(),
        "no batch may precede the publisher's first"
    );
    lab.prime().await;
    let first = read(&mut stream).await;
    assert_eq!(first.sequence_number, 0);
    assert!(!load_only_marker(&first));
    let beat = read(&mut stream).await;
    assert!(load_only_marker(&beat));
    assert_eq!(beat.sequence_number, 0);
}

#[tokio::test]
async fn a_subscriber_that_asks_gets_records_before_the_publishers_first_batch() {
    let loads = StubLoads::new(0, 0);
    let mut lab = start_lab_with_loads_at(
        Arc::clone(&loads),
        Duration::from_millis(20),
        Duration::from_millis(60),
        Duration::from_millis(100),
        false,
    )
    .await;
    let mut stream = lab
        .subscribe_from_the_start(0)
        .expect("live from the start");
    let first = timeout(Duration::from_millis(300), stream.next())
        .await
        .expect("a record before the publisher's first batch")
        .expect("an item")
        .expect("a batch");
    assert!(load_only_marker(&first), "{first:?}");
    assert_eq!((first.sequence_number, first.events.len()), (0, 0));
    assert_eq!(record_of(&first).running_requests, 0);
    loads.set(1, 0);
    timeout(Duration::from_secs(5), async {
        loop {
            let batch = read(&mut stream).await;
            assert!(load_only_marker(&batch), "{batch:?}");
            assert_eq!(batch.sequence_number, 0);
            if record_of(&batch).running_requests == 1 {
                break;
            }
        }
    })
    .await
    .expect("the moved record within the deadline");
    lab.prime().await;
    let live = loop {
        let batch = read(&mut stream).await;
        if !load_only_marker(&batch) {
            break batch;
        }
    };
    assert_eq!(live.sequence_number, 0);
    assert!(!live.events.is_empty(), "{live:?}");
    let beat = read(&mut stream).await;
    assert!(load_only_marker(&beat));
    assert_eq!(beat.sequence_number, 0);
}

#[test]
fn prefill_capacity_changes_use_the_throughput_tolerance() {
    let mut last = common::EngineLoad::default();
    let mut current = last.clone();
    assert!(!load_changed(&last, &current));
    current.prefill_throughput = Some(1_000.0);
    assert!(load_changed(&last, &current));
    assert!(load_changed(&current, &last));
    for (before, after, changed) in [
        (1_000.0, 1_001.0, false),
        (1_000.0, 1_049.0, false),
        (10_000.0, 10_051.0, true),
        (10.0, 11.0, true),
    ] {
        last.prefill_throughput = Some(before);
        current.prefill_throughput = Some(after);
        assert_eq!(load_changed(&last, &current), changed);
        assert_eq!(load_changed(&current, &last), changed);
    }
}

#[test]
fn request_and_resident_token_counts_alone_change_the_load_record() {
    let idle = common::EngineLoad::default();
    for changed in [
        common::EngineLoad {
            running_requests: 1,
            ..idle.clone()
        },
        common::EngineLoad {
            num_resident_tokens: Some(0),
            ..idle.clone()
        },
        common::EngineLoad {
            num_resident_tokens: Some(100),
            ..idle.clone()
        },
    ] {
        assert!(load_changed(&idle, &changed));
        assert!(load_changed(&changed, &idle));
        assert!(!load_changed(&changed, &changed));
    }
}

#[test]
fn a_rank_mask_change_alone_changes_the_load_record() {
    let before = common::EngineLoad {
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b0011),
        ..Default::default()
    };
    for mask in [Some(0b1100), Some(0b0111), None] {
        let after = common::EngineLoad {
            dp_rank_mask: mask,
            ..before.clone()
        };
        assert!(load_changed(&before, &after));
        assert!(load_changed(&after, &before));
    }
    assert!(!load_changed(&before, &before.clone()));
}

#[tokio::test]
async fn install_handshake_relay_reconciles_offsets_and_rejects_ambiguous_fallbacks() {
    use engine_zmq_adapter::EosTokenIds;
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::{EngineCoreReadyResponse, KvEventsConfig},
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;

    use crate::{
        metrics::{Identity, ServicerMetrics},
        servicer::Shared as ServicerShared,
    };

    fn test_shared(boot: KvRelayState) -> ServicerShared {
        let metrics = ServicerMetrics::new(
            &Identity {
                model: "m".to_string(),
                wire: "test",
                ranks: 1,
                max_model_len: 8,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
                serves_realtime: false,
            },
            false,
        )
        .expect("metrics");
        ServicerShared::new(boot, metrics, None, None)
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Outcome {
        Ready(Vec<RankSource>),
        Disabled,
        Pending,
    }

    async fn run(
        boot: KvRelayState,
        locality: EndpointLocality,
        boot_endpoint: &str,
        boot_replay: &str,
        peers: Vec<(EngineId, EngineCoreReadyResponse)>,
    ) -> Outcome {
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let count = peers.len();
        let connects = peers
            .into_iter()
            .map(|(id, ready)| connect_to_frontend(&hs, id, ready));
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                count,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            futures::future::join_all(connects),
        );
        let client = client.expect("connect");
        let _engines: Vec<_> = engines.into_iter().map(Result::unwrap).collect();
        let shared = test_shared(boot);
        install_handshake_relay(&shared, &client, locality, boot_endpoint, boot_replay, "");
        match shared.kv_relay_state() {
            KvRelayState::Ready(r) => Outcome::Ready(r.sources().to_vec()),
            KvRelayState::Disabled => Outcome::Disabled,
            KvRelayState::Pending => Outcome::Pending,
        }
    }

    let ready = |rank: u32, cfg: Option<KvEventsConfig>| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        kv_events_config: cfg,
        ..default_ready_response()
    };

    // Lone rank 1 over loopback TCP offsets both publish and replay ports by rank (1), not 0.
    assert_eq!(
        run(
            KvRelayState::Pending,
            EndpointLocality::LoopbackTcp,
            "tcp://127.0.0.1:45557",
            "tcp://127.0.0.1:45657",
            vec![(EngineId::from_engine_index(1), ready(1, None))],
        )
        .await,
        Outcome::Ready(vec![RankSource {
            rank: 1,
            endpoint: "tcp://127.0.0.1:45558".into(),
            replay_endpoint: Some("tcp://127.0.0.1:45658".into()),
            topic: None,
        }])
    );

    // Same-host boot relay covering only [0] is replaced when engines [0, 1] connect on TCP.
    assert_eq!(
        run(
            boot_relay_state("ipc:///tmp/b", "tcp://127.0.0.1:45557", None, "", 1),
            EndpointLocality::SameHost,
            "tcp://127.0.0.1:45557",
            "",
            vec![
                (EngineId::from_engine_index(0), ready(0, None)),
                (EngineId::from_engine_index(1), ready(1, None)),
            ],
        )
        .await,
        Outcome::Ready(vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:45557".into(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:45558".into(),
                replay_endpoint: None,
                topic: None,
            },
        ])
    );

    // Same-host Ready arm keeps the engine's reported endpoint and topic.
    let reported = KvEventsConfig {
        enable_kv_cache_events: true,
        publisher: "zmq".into(),
        endpoint: "ipc:///tmp/rank1.sock".into(),
        replay_endpoint: None,
        buffer_steps: 1000,
        hwm: 1000,
        max_queue_size: 1000,
        topic: "kv-r1".into(),
    };
    assert_eq!(
        run(
            boot_relay_state("ipc:///tmp/b", "ipc:///tmp/kv.sock", None, "", 1),
            EndpointLocality::SameHost,
            "ipc:///tmp/kv.sock",
            "",
            vec![(EngineId::from_engine_index(1), ready(1, Some(reported)))],
        )
        .await,
        Outcome::Ready(vec![RankSource {
            rank: 1,
            endpoint: "ipc:///tmp/rank1.sock".into(),
            replay_endpoint: None,
            topic: Some("kv-r1".into()),
        }])
    );

    // Same-host Unroutable arm (ephemeral port 0) disables the mismatched boot relay.
    let bad = KvEventsConfig {
        enable_kv_cache_events: true,
        publisher: "zmq".into(),
        endpoint: "tcp://127.0.0.1:0".into(),
        replay_endpoint: None,
        buffer_steps: 1000,
        hwm: 1000,
        max_queue_size: 1000,
        topic: String::new(),
    };
    assert_eq!(
        run(
            boot_relay_state("ipc:///tmp/b", "ipc:///tmp/kv.sock", None, "", 1),
            EndpointLocality::SameHost,
            "ipc:///tmp/kv.sock",
            "",
            vec![(EngineId::from_engine_index(1), ready(1, Some(bad)))],
        )
        .await,
        Outcome::Disabled
    );

    // Collapsed duplicate opaque ranks disable loopback TCP fallback instead of partial/pending.
    assert_eq!(
        run(
            KvRelayState::Pending,
            EndpointLocality::LoopbackTcp,
            "tcp://127.0.0.1:45557",
            "",
            vec![
                (EngineId::from(b"opaque-a"), ready(0, None)),
                (EngineId::from(b"opaque-b"), ready(0, None)),
            ],
        )
        .await,
        Outcome::Disabled
    );

    // Collapsed ranks on same host replace even a boot relay covering [0] and disable it.
    assert_eq!(
        run(
            boot_relay_state("ipc:///tmp/b", "ipc:///tmp/kv.sock", None, "", 1),
            EndpointLocality::SameHost,
            "ipc:///tmp/kv.sock",
            "",
            vec![
                (EngineId::from(b"opaque-a"), ready(0, None)),
                (EngineId::from(b"opaque-b"), ready(0, None)),
            ],
        )
        .await,
        Outcome::Disabled
    );

    // Two ranks on one same-host ipc:// path collide after offsetting, so the relay is disabled.
    assert_eq!(
        run(
            boot_relay_state("ipc:///tmp/b", "ipc:///tmp/kv.sock", None, "", 1),
            EndpointLocality::SameHost,
            "ipc:///tmp/kv.sock",
            "",
            vec![
                (EngineId::from_engine_index(0), ready(0, None)),
                (EngineId::from_engine_index(1), ready(1, None)),
            ],
        )
        .await,
        Outcome::Disabled
    );

    // Distinct publish ports with one shared ipc:// replay endpoint disable the ambiguous relay.
    assert_eq!(
        run(
            KvRelayState::Pending,
            EndpointLocality::LoopbackTcp,
            "tcp://127.0.0.1:45557",
            "ipc:///tmp/replay.sock",
            vec![
                (EngineId::from_engine_index(0), ready(0, None)),
                (EngineId::from_engine_index(1), ready(1, None)),
            ],
        )
        .await,
        Outcome::Disabled
    );
}

/// A replay ROUTER bound on a free port, and its endpoint.
async fn bare_replay_router() -> (RouterSocket, String) {
    let mut router = RouterSocket::new();
    let endpoint = router
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("router binds")
        .to_string();
    (router, endpoint)
}

fn replay_reply(identity: &[u8], sequence: u64) -> ZmqMessage {
    let mut reply = ZmqMessage::from(identity.to_vec());
    reply.push_back(Vec::new().into());
    reply.push_back(b"kv".to_vec().into());
    reply.push_back(sequence.to_be_bytes().to_vec().into());
    reply.push_back(vec![0u8; 4].into());
    reply
}

fn sequences(page: &[(u64, Vec<u8>)]) -> Vec<u64> {
    page.iter().map(|(sequence, _)| *sequence).collect()
}

#[tokio::test]
async fn a_gap_fills_page_stops_at_the_gaps_end_and_asks_no_more() {
    let (mut router, endpoint) = bare_replay_router().await;
    let engine = async {
        let request = router.recv().await.expect("request");
        let frames = replay_request_frames(&request, 5);
        for sequence in 5..=900 {
            let _ = router.send(replay_reply(&frames[0], sequence)).await;
        }
        timeout(Duration::from_millis(600), router.recv())
            .await
            .is_err()
    };
    let mut replay = Replay::new(
        &endpoint,
        5,
        Some(7),
        Duration::from_secs(2),
        Duration::from_millis(200),
    );
    let relay = async {
        let page = replay.next_page().await.expect("a page").expect("batches");
        let stopped = replay.next_page().await.expect("no error").is_none();
        (sequences(&page), stopped)
    };
    let (asked_no_more, (page, stopped)) = tokio::join!(engine, relay);
    assert_eq!(page, vec![5, 6, 7]);
    assert!(stopped);
    assert!(!replay.complete());
    assert!(asked_no_more, "no second page was asked");
}

#[tokio::test]
async fn live_batches_queued_while_the_start_replay_pages_are_not_a_restart() {
    let mut lab = start_lab_unanswered(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    for sequence in 0..=4 {
        lab.publish(sequence, &batch2).await;
    }
    lab.send_replay(
        &request,
        &[
            (1, batch2.clone()),
            (2, batch2.clone()),
            (3, batch2.clone()),
            (4, batch2.clone()),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 5).await;
    lab.publish(5, &batch2).await;
    wait_relayed(&lab.relay, 6).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.primed_batches,
            counts.publisher_restarts,
            counts.publisher_gaps,
        ),
        (6, 5, 0, 0),
        "{counts:?}"
    );
    assert_eq!(
        counts.live_duplicates, 5,
        "every queued live copy is read and dropped: {counts:?}"
    );
}

#[tokio::test]
async fn a_buffer_that_rolls_between_start_replay_pages_ends_the_start_replay_before_the_roll() {
    let (logs, _subscribed) = testing::thread_logs(tracing::Level::WARN);
    let mut lab = start_lab_unanswered(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    for sequence in 2..=5 {
        lab.publish(sequence, &batch2).await;
    }
    lab.send_replay(&request, &[(4, batch2.clone()), (5, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 6).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.primed_batches,
            counts.publisher_restarts,
            counts.publisher_gaps,
            counts.gap_batches_lost,
            counts.live_duplicates,
        ),
        (6, 2, 0, 0, 0, 0),
        "{counts:?}"
    );
    let endpoint = &lab.relay.sources()[0].endpoint;
    let rolled: Vec<String> = logs
        .lines_containing(endpoint)
        .into_iter()
        .filter(|line| line.contains("rolled between start replay pages"))
        .collect();
    assert_eq!(rolled.len(), 1, "the roll is warned once: {rolled:?}");
}

#[tokio::test]
async fn a_start_replay_ended_at_a_roll_is_filled_at_the_next_live_batch() {
    let mut lab = start_lab_unanswered(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    lab.send_replay(&request, &[(4, batch2.clone()), (5, batch2.clone())])
        .await;
    lab.publish(6, &batch2).await;
    let request = lab.replay_requested(2).await;
    lab.send_replay(&request, &[(4, batch2.clone()), (5, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 5).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.primed_batches,
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.publisher_restarts,
        ),
        (5, 2, 2, 2, 0),
        "{counts:?}"
    );
}

/// A start replay that ends at the publisher's batch 1, and a live batch 1
/// with another payload: the sequence alone reads as a repeat of the
/// cursor's, but the payload is not the one the replay gave, so it is a
/// publisher that restarted and counted up to 1 again (its live 0 missed).
#[tokio::test]
async fn the_replay_tips_sequence_live_with_another_payload_is_a_restart() {
    let mut lab = start_lab_unanswered(100, true).await;
    let old = store_payload(1.0, &[-1], None);
    let new = store_payload(100.0, &[-10], None);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_replay(&request, &[(0, old.clone()), (1, old.clone())])
        .await;
    wait_relayed(&lab.relay, 2).await;
    lab.publish(1, &new).await;
    wait_relayed(&lab.relay, 3).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.publisher_restarts,
            counts.live_duplicates,
        ),
        (3, 1, 0),
        "{counts:?}"
    );
}

/// The live copies of what the start replay relayed, queued while it paged,
/// are the engine's progress: each tells the load source once, a repeat of
/// one does not, and a new live batch does as usual.
#[tokio::test]
async fn the_live_copies_of_replayed_batches_are_the_engines_progress_once() {
    let loads = StubLoads::new(1, 0);
    let mut lab = start_lab_unanswered(100, true).await;
    lab.relay.set_load_source(Arc::<StubLoads>::clone(&loads));
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    for sequence in 0..=4 {
        lab.publish(sequence, &batch2).await;
    }
    lab.send_replay(
        &request,
        &[
            (1, batch2.clone()),
            (2, batch2.clone()),
            (3, batch2.clone()),
            (4, batch2.clone()),
        ],
    )
    .await;
    wait_progress(&loads, 5).await;
    lab.publish(4, &batch2).await;
    lab.publish(5, &batch2).await;
    wait_relayed(&lab.relay, 6).await;
    wait_progress(&loads, 6).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            loads.progress(),
            counts.live_duplicates,
            counts.publisher_restarts
        ),
        (6, 6, 0),
        "five copies and one new batch, not the repeat: {counts:?}"
    );
}

/// A start replay whose page after the first fails still settles the
/// start (the next page may come from a restarted engine, so it is not
/// asked from where the pages stopped): the next live batch fills the rest
/// as its gap.
#[tokio::test]
async fn a_start_replay_cut_short_is_filled_at_the_next_live_batch() {
    let mut lab = start_lab_unanswered(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    // A reply the pager cannot read: page two fails.
    let mut malformed = ZmqMessage::from(request[0].clone());
    malformed.push_back(Vec::new().into());
    lab.router
        .as_mut()
        .expect("a replay socket")
        .send(malformed)
        .await
        .expect("reply");
    wait_relayed(&lab.relay, 2).await;
    lab.publish(5, &batch2).await;
    let request = lab.replay_requested(2).await;
    lab.send_replay(
        &request,
        &[
            (2, batch2.clone()),
            (3, batch2.clone()),
            (4, batch2.clone()),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 6).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.primed_batches,
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.publisher_restarts,
        ),
        (6, 2, 3, 0, 0),
        "{counts:?}"
    );
}

#[tokio::test]
async fn a_restart_between_start_replay_pages_is_a_restart() {
    let mut lab = start_lab_unanswered(100, true).await;
    let old = store_payload(1.0, &[-1], None);
    let new = |seq: u64| store_payload(100.0 + seq as f64, &[-(seq as i64) - 10], None);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, old.clone()), (1, old.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    for sequence in 0..=4 {
        lab.publish(sequence, &new(sequence)).await;
    }
    lab.send_replay(
        &request,
        &[(1, new(1)), (2, new(2)), (3, new(3)), (4, new(4))],
    )
    .await;
    wait_relayed(&lab.relay, 7).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.primed_batches,
            counts.publisher_restarts,
            counts.live_duplicates,
        ),
        (7, 0, 1, 0),
        "{counts:?}"
    );
}

#[tokio::test]
async fn a_restart_between_start_replay_pages_without_live_prefix_is_detected() {
    let mut lab = start_lab_unanswered(100, true).await;
    let old = store_payload(1.0, &[-1], None);
    let new = |seq: u64| store_payload(100.0 + seq as f64, &[-(seq as i64) - 10], None);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, old.clone()), (1, old.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    lab.send_replay(
        &request,
        &[(1, new(1)), (2, new(2)), (3, new(3)), (4, new(4))],
    )
    .await;
    let retry = lab.replay_requested(0).await;
    lab.send_replay(
        &retry,
        &[
            (0, new(0)),
            (1, new(1)),
            (2, new(2)),
            (3, new(3)),
            (4, new(4)),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 7).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.primed_batches,
            counts.publisher_restarts,
            counts.live_duplicates,
        ),
        (7, 5, 1, 0),
        "{counts:?}"
    );
    let mut fresh = lab.subscribe(0).expect("resynced history");
    let mut hashes = Vec::new();
    for _ in 0..5 {
        let batch = read(&mut fresh).await;
        hashes.extend(stored_hashes(&batch).into_iter().flat_map(|(_, hs)| hs));
    }
    assert!(
        !hashes.contains(&-1),
        "stale old block survived: {hashes:?}"
    );
    for seq in 0..=4 {
        assert!(
            hashes.contains(&(-(seq as i64) - 10)),
            "missing new block for seq {seq}: {hashes:?}"
        );
    }
}

/// Startup replay installs sequence 0=A, then a restarted vLLM publisher sends
/// a non-clearing live batch 0=B: comparing the outstanding replayed-ahead
/// digest must classify 0=B as a restart rather than a sequence-only duplicate.
#[tokio::test]
async fn a_restarted_vllm_batch_at_same_sequence_zero_is_a_restart() {
    let mut lab = start_lab_unanswered(100, true).await;
    let old_zero = store_payload(1.0, &[-11], None);
    let new_zero = store_payload(200.0, &[-22], None);
    let request = lab.replay_requested(0).await;
    lab.send_replay(&request, &[(0, old_zero)]).await;
    wait_relayed(&lab.relay, 1).await;

    // Restarted publisher emits a non-clearing batch at sequence 0 with a
    // different payload.
    lab.publish(0, &new_zero).await;
    wait_relayed(&lab.relay, 2).await;

    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.relayed,
            counts.primed_batches,
            counts.publisher_restarts,
            counts.live_duplicates,
        ),
        (2, 1, 1, 0),
        "{counts:?}"
    );
    let mut fresh = lab.subscribe(0).expect("resynced history");
    let chunk = read(&mut fresh).await;
    let hashes: Vec<i64> = stored_hashes(&chunk)
        .into_iter()
        .flat_map(|(_, hs)| hs)
        .collect();
    assert_eq!(hashes, vec![-22], "stale 0=A must be replaced by 0=B");
}

#[tokio::test]
async fn a_start_replay_ended_at_a_roll_is_not_reported_complete() {
    for (first, level) in [(0, "INFO"), (5, "WARN")] {
        let line = primed_line_after_a_roll(first).await;
        assert!(line.contains(level), "{line}");
        assert!(line.contains("complete=false"), "{line}");
    }
}

/// Runs in a process of its own: a parallel test's live dispatcher would hide the loss.
#[test]
fn a_thread_logs_line_is_kept_though_another_thread_with_no_subscriber_met_it_first() {
    const NAME: &str = "kv_events::tests::\
                        a_thread_logs_line_is_kept_though_another_thread_with_no_subscriber_met_it_first";
    const ALONE: &str = "SMG_ENGINE_SERVICER_THREAD_LOGS_ALONE";
    const LINE: &str = "a line another thread met first";
    fn say() {
        tracing::info!("{LINE}");
    }

    if std::env::var_os(ALONE).is_none() {
        let this = std::env::current_exe().expect("this executable");
        let child = std::process::Command::new(this)
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(ALONE, "1")
            .output()
            .expect("the case's own process");
        let mut said = String::from_utf8_lossy(&child.stdout).into_owned();
        said.push_str(&String::from_utf8_lossy(&child.stderr));
        assert!(
            child.status.success() && said.contains("1 passed"),
            "{said}"
        );
        return;
    }

    let (logs, _subscribed) = testing::thread_logs(tracing::Level::INFO);
    std::thread::spawn(say)
        .join()
        .expect("the other thread ends");
    say();
    assert_eq!(logs.lines_containing(LINE).len(), 1);
}

async fn primed_line_after_a_roll(first: u64) -> String {
    let (logs, _subscribed) = testing::thread_logs(tracing::Level::INFO);
    let mut lab = start_lab_unanswered(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.replay_requested(0).await;
    lab.send_truncated_replay(
        &request,
        &[(first, batch2.clone()), (first + 1, batch2.clone())],
    )
    .await;
    let request = lab.replay_requested(first + 1).await;
    lab.send_replay(
        &request,
        &[(first + 4, batch2.clone()), (first + 5, batch2.clone())],
    )
    .await;
    let endpoint = lab.relay.sources()[0].endpoint.clone();
    let primed = || -> Vec<String> {
        logs.lines_containing(&endpoint)
            .into_iter()
            .filter(|line| line.contains("primed from the publisher's replay"))
            .collect()
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while primed().is_empty() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let lines = primed();
    assert_eq!(lines.len(), 1, "one primed line: {lines:?}");
    assert_eq!(lab.relay.counts().primed_batches, 2);
    lines[0].clone()
}

#[tokio::test]
async fn a_snapshot_between_start_replay_pages_knows_what_the_replay_lacks() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(9, &batch2, 0).await;
    lab.send_truncated_replay(&request, &[(5, batch2.clone()), (6, batch2.clone())])
        .await;
    let request = lab.replay_requested(7).await;
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(5),
        "{chunk:?}"
    );
    lab.send_replay(&request, &[(7, batch2.clone()), (8, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 5).await;
    assert_eq!(lab.relay.counts().unknown_before_start, 5);
}

#[tokio::test]
async fn a_gap_page_that_skips_past_the_gaps_end_mid_burst_is_asked_again() {
    assert_eq!(
        gap_pages_after_a_skip(2, 9, &[2, 3, 20], 4).await,
        vec![vec![2, 3], (4..=9).collect::<Vec<u64>>()]
    );
    assert_eq!(
        gap_pages_after_a_skip(2, 4, &[2, 5], 3).await,
        vec![vec![2], vec![3, 4]]
    );
}

async fn gap_pages_after_a_skip(from: u64, until: u64, first: &[u64], again: u64) -> Vec<Vec<u64>> {
    let (mut router, endpoint) = bare_replay_router().await;
    let engine = async {
        let request = router.recv().await.expect("request");
        let frames = replay_request_frames(&request, from);
        for &sequence in first {
            router
                .send(replay_reply(&frames[0], sequence))
                .await
                .expect("reply");
        }
        let request = router.recv().await.expect("second request");
        let frames = replay_request_frames(&request, again);
        for sequence in again..=until {
            router
                .send(replay_reply(&frames[0], sequence))
                .await
                .expect("reply");
        }
        std::future::pending::<()>().await;
    };
    let mut replay = Replay::new(
        &endpoint,
        from,
        Some(until),
        Duration::from_secs(2),
        Duration::from_millis(100),
    );
    let relay = async {
        let mut pages = Vec::new();
        while let Some(page) = replay.next_page().await.expect("an answer") {
            pages.push(sequences(&page));
        }
        pages
    };
    tokio::select! {
        pages = relay => pages,
        () = engine => unreachable!("the engine never returns"),
    }
}

#[tokio::test]
async fn a_gap_the_buffer_rolled_past_ends_the_replay_without_a_silence_warning() {
    let (logs, _subscribed) = testing::thread_logs(tracing::Level::WARN);
    let (mut router, endpoint) = bare_replay_router().await;
    let engine = async {
        let request = router.recv().await.expect("request");
        let frames = replay_request_frames(&request, 2);
        for sequence in 8..=9 {
            router
                .send(replay_reply(&frames[0], sequence))
                .await
                .expect("reply");
        }
        std::future::pending::<()>().await;
    };
    let mut replay = Replay::new(
        &endpoint,
        2,
        Some(3),
        Duration::from_secs(2),
        Duration::from_millis(100),
    );
    let relay = async {
        let mut pages = Vec::new();
        while let Some(page) = replay.next_page().await.expect("an answer") {
            pages.push(sequences(&page));
        }
        pages
    };
    let pages = tokio::select! {
        pages = relay => pages,
        () = engine => unreachable!("the engine never returns"),
    };
    assert_eq!(pages, vec![Vec::<u64>::new()]);
    assert!(!replay.complete());
    let lines = logs.lines_containing(&endpoint);
    assert!(lines.is_empty(), "no warning: {lines:?}");
}

#[tokio::test]
async fn a_page_that_fails_after_the_first_keeps_what_the_first_brought() {
    let (logs, _subscribed) = testing::thread_logs(tracing::Level::WARN);
    let (mut router, endpoint) = bare_replay_router().await;
    let engine = async {
        let request = router.recv().await.expect("request");
        let frames = replay_request_frames(&request, 0);
        for sequence in 0..=1 {
            router
                .send(replay_reply(&frames[0], sequence))
                .await
                .expect("reply");
        }
        // Silence ends the page at the mark it never reached, so the pager asks again.
        let request = router.recv().await.expect("second request");
        let frames = replay_request_frames(&request, 2);
        let mut malformed = ZmqMessage::from(frames[0].clone());
        malformed.push_back(Vec::new().into());
        router.send(malformed).await.expect("reply");
        std::future::pending::<()>().await;
    };
    let mut replay = Replay::new(
        &endpoint,
        0,
        None,
        Duration::from_secs(2),
        Duration::from_millis(100),
    );
    let relay = async {
        let mut pages = Vec::new();
        while let Some(page) = replay.next_page().await.expect("only a first page errs") {
            pages.push(sequences(&page));
        }
        pages
    };
    let pages = tokio::select! {
        pages = relay => pages,
        () = engine => unreachable!("the engine never returns"),
    };
    assert_eq!(pages, vec![vec![0, 1]]);
    assert!(!replay.complete());
    let lines = logs.lines_containing(&endpoint);
    assert_eq!(lines.len(), 1, "one warning line: {lines:?}");
    assert!(
        lines[0].contains("page failure") && lines[0].contains("malformed replay reply"),
        "{}",
        lines[0]
    );
}

#[test]
fn sources_from_engines_resolves_per_rank_endpoints_across_hosts() {
    use engine_zmq_client::{
        mock_engine::default_ready_response,
        protocol::handshake::{EngineCoreReadyResponse, KvEventsConfig},
        transport::ConnectedEngine,
        EngineId,
    };

    let engine = |rank: u32, kv_events_config: Option<KvEventsConfig>| ConnectedEngine {
        engine_id: EngineId::from_engine_index(rank),
        ready_response: EngineCoreReadyResponse {
            data_parallel_rank: rank,
            kv_events_config,
            ..default_ready_response()
        },
    };
    let zmq = |endpoint: &str, replay: Option<&str>, topic: &str| KvEventsConfig {
        enable_kv_cache_events: true,
        publisher: "zmq".to_string(),
        endpoint: endpoint.to_string(),
        replay_endpoint: replay.map(str::to_string),
        buffer_steps: 1000,
        hwm: 1000,
        max_queue_size: 1000,
        topic: topic.to_string(),
    };

    let engines = vec![
        engine(
            2,
            Some(zmq(
                "tcp://10.0.0.2:5559",
                Some("tcp://10.0.0.2:6559"),
                "kv",
            )),
        ),
        engine(0, Some(zmq("tcp://*:5557", Some("tcp://0.0.0.0:6557"), ""))),
        engine(1, Some(zmq("tcp://[::]:5561", None, "node1"))),
    ];

    assert_eq!(
        sources_from_engines(&engines, EndpointLocality::SameHost),
        HandshakeKvSources::Ready {
            sources: vec![
                RankSource {
                    rank: 0,
                    endpoint: "tcp://127.0.0.1:5557".to_string(),
                    replay_endpoint: Some("tcp://127.0.0.1:6557".to_string()),
                    topic: Some(String::new()),
                },
                RankSource {
                    rank: 1,
                    endpoint: "tcp://[::1]:5561".to_string(),
                    replay_endpoint: None,
                    topic: Some("node1".to_string()),
                },
                RankSource {
                    rank: 2,
                    endpoint: "tcp://10.0.0.2:5559".to_string(),
                    replay_endpoint: Some("tcp://10.0.0.2:6559".to_string()),
                    topic: Some("kv".to_string()),
                },
            ],
        }
    );

    let cross_host = vec![
        engine(
            1,
            Some(zmq(
                "tcp://[fd00::2]:41002",
                Some("tcp://[fd00::2]:42002"),
                "kv",
            )),
        ),
        engine(0, Some(zmq("tcp://10.0.0.1:41001", None, ""))),
    ];
    assert_eq!(
        sources_from_engines(&cross_host, EndpointLocality::CrossHostTcp),
        HandshakeKvSources::Ready {
            sources: vec![
                RankSource {
                    rank: 0,
                    endpoint: "tcp://10.0.0.1:41001".to_string(),
                    replay_endpoint: None,
                    topic: Some(String::new()),
                },
                RankSource {
                    rank: 1,
                    endpoint: "tcp://[fd00::2]:41002".to_string(),
                    replay_endpoint: Some("tcp://[fd00::2]:42002".to_string()),
                    topic: Some("kv".to_string()),
                },
            ],
        }
    );

    assert_eq!(
        sources_from_engines(
            &[
                engine(0, None),
                engine(
                    1,
                    Some(KvEventsConfig {
                        enable_kv_cache_events: false,
                        ..zmq("tcp://10.0.0.1:5558", None, "")
                    }),
                ),
                engine(
                    2,
                    Some(KvEventsConfig {
                        publisher: "null".to_string(),
                        ..zmq("tcp://10.0.0.2:5560", None, "")
                    }),
                ),
            ],
            EndpointLocality::CrossHostTcp,
        ),
        HandshakeKvSources::NoneReported
    );

    for locality in [
        EndpointLocality::SameHost,
        EndpointLocality::LoopbackTcp,
        EndpointLocality::CrossHostTcp,
    ] {
        let partial = vec![
            engine(0, Some(zmq("tcp://10.0.0.1:41001", None, ""))),
            engine(1, None),
        ];
        assert_eq!(
            sources_from_engines(&partial, locality),
            HandshakeKvSources::Unroutable,
            "expected partial subset reporting to be rejected under {locality:?}"
        );
    }

    let dup_endpoint = vec![
        engine(0, Some(zmq("tcp://10.0.0.1:5557", None, ""))),
        engine(1, Some(zmq("tcp://10.0.0.1:5557", None, ""))),
    ];
    assert_eq!(
        sources_from_engines(&dup_endpoint, EndpointLocality::CrossHostTcp),
        HandshakeKvSources::Unroutable
    );
    let dup_same_host_wildcard = vec![
        engine(0, Some(zmq("tcp://*:5557", None, ""))),
        engine(1, Some(zmq("tcp://0.0.0.0:5557", None, ""))),
    ];
    assert_eq!(
        sources_from_engines(&dup_same_host_wildcard, EndpointLocality::SameHost),
        HandshakeKvSources::Unroutable
    );
    let dup_replay = vec![
        engine(
            0,
            Some(zmq("tcp://10.0.0.1:41001", Some("tcp://10.0.0.1:6557"), "")),
        ),
        engine(
            1,
            Some(zmq("tcp://10.0.0.2:41002", Some("tcp://10.0.0.1:6557"), "")),
        ),
    ];
    assert_eq!(
        sources_from_engines(&dup_replay, EndpointLocality::CrossHostTcp),
        HandshakeKvSources::Unroutable
    );
}

#[test]
fn sources_from_engines_refuses_unroutable_endpoints_on_tcp_transport() {
    use engine_zmq_client::{
        mock_engine::default_ready_response,
        protocol::handshake::{EngineCoreReadyResponse, KvEventsConfig},
        transport::ConnectedEngine,
        EngineId,
    };

    assert_eq!(
        EndpointLocality::from_base_url("ipc:///tmp/servicer-1"),
        EndpointLocality::SameHost
    );
    assert_eq!(
        EndpointLocality::from_base_url("tcp://127.0.0.1:13345"),
        EndpointLocality::LoopbackTcp
    );
    assert_eq!(
        EndpointLocality::from_base_url("tcp://localhost:13345"),
        EndpointLocality::LoopbackTcp
    );
    assert_eq!(
        EndpointLocality::from_base_url("tcp://[::1]:13345"),
        EndpointLocality::LoopbackTcp
    );
    assert_eq!(
        EndpointLocality::from_base_url("tcp://10.0.0.5:13345"),
        EndpointLocality::CrossHostTcp
    );
    assert_eq!(
        EndpointLocality::from_base_url("tcp://[fd00::5]:13345"),
        EndpointLocality::CrossHostTcp
    );
    assert_eq!(
        EndpointLocality::from_base_url("tcp://leader:13345"),
        EndpointLocality::CrossHostTcp
    );

    let engine = |rank: u32, endpoint: &str, replay: Option<&str>| ConnectedEngine {
        engine_id: EngineId::from_engine_index(rank),
        ready_response: EngineCoreReadyResponse {
            data_parallel_rank: rank,
            kv_events_config: Some(KvEventsConfig {
                enable_kv_cache_events: true,
                publisher: "zmq".to_string(),
                endpoint: endpoint.to_string(),
                replay_endpoint: replay.map(str::to_string),
                buffer_steps: 1000,
                hwm: 1000,
                max_queue_size: 1000,
                topic: "kv".to_string(),
            }),
            ..default_ready_response()
        },
    };

    for bad_endpoint in [
        "tcp://*:5557",
        "tcp://*:0",
        "tcp://0.0.0.0:5557",
        "tcp://[::]:5557",
        "tcp://:::5557",
        "tcp://127.0.0.1:5557",
        "tcp://localhost:5557",
        "tcp://[::1]:5557",
        "ipc:///tmp/kv.sock",
        "inproc://kv",
    ] {
        let engines = vec![
            engine(0, "tcp://10.0.0.1:41001", None),
            engine(1, bad_endpoint, None),
        ];
        assert_eq!(
            sources_from_engines(&engines, EndpointLocality::CrossHostTcp),
            HandshakeKvSources::Unroutable,
            "expected cross-host tcp to reject endpoint {bad_endpoint}"
        );

        let replay_engines = vec![
            engine(0, "tcp://10.0.0.1:41001", None),
            engine(1, "tcp://10.0.0.2:41002", Some(bad_endpoint)),
        ];
        assert_eq!(
            sources_from_engines(&replay_engines, EndpointLocality::CrossHostTcp),
            HandshakeKvSources::Unroutable,
            "expected cross-host tcp to reject replay_endpoint {bad_endpoint}"
        );
    }

    let loopback_explicit = vec![
        engine(0, "tcp://127.0.0.1:41001", None),
        engine(1, "tcp://127.0.0.1:41002", None),
    ];
    assert!(matches!(
        sources_from_engines(&loopback_explicit, EndpointLocality::LoopbackTcp),
        HandshakeKvSources::Ready { sources } if sources.len() == 2
    ));

    for wildcard in ["tcp://*:5557", "tcp://0.0.0.0:5557", "tcp://[::]:5557"] {
        let loopback_wildcard = vec![
            engine(0, "tcp://127.0.0.1:41001", None),
            engine(1, wildcard, None),
        ];
        assert_eq!(
            sources_from_engines(&loopback_wildcard, EndpointLocality::LoopbackTcp),
            HandshakeKvSources::Unroutable,
            "expected multi-rank loopback tcp to reject wildcard {wildcard}"
        );
    }

    assert_eq!(
        sources_from_engines(
            &[engine(0, "tcp://*:5557", None)],
            EndpointLocality::LoopbackTcp
        ),
        HandshakeKvSources::Ready {
            sources: vec![RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:5557".to_string(),
                replay_endpoint: None,
                topic: Some("kv".to_string()),
            }],
        }
    );
}

#[test]
fn fallback_refusal_reason_guards_unroutable_and_ephemeral_port_zero_endpoints() {
    assert!(
        fallback_refusal_reason("tcp://10.0.0.5:5557", "", EndpointLocality::CrossHostTcp, 2,)
            .is_some()
    );

    for bad in [
        "tcp://*:5557",
        "tcp://*:0",
        "tcp://0.0.0.0:5557",
        "tcp://[::]:5557",
        "tcp://127.0.0.1:5557",
        "tcp://localhost:5557",
        "tcp://[::1]:5557",
        "ipc:///tmp/kv.sock",
    ] {
        assert!(
            fallback_refusal_reason(bad, "", EndpointLocality::CrossHostTcp, 1).is_some(),
            "expected cross-host 1-rank fallback to refuse endpoint {bad}"
        );
        assert!(
            fallback_refusal_reason(
                "tcp://10.0.0.5:5557",
                bad,
                EndpointLocality::CrossHostTcp,
                1
            )
            .is_some(),
            "expected cross-host 1-rank fallback to refuse replay_endpoint {bad}"
        );
    }

    assert!(fallback_refusal_reason(
        "tcp://10.0.0.5:5557",
        "tcp://10.0.0.5:6557",
        EndpointLocality::CrossHostTcp,
        1,
    )
    .is_none());

    for locality in [
        EndpointLocality::SameHost,
        EndpointLocality::LoopbackTcp,
        EndpointLocality::CrossHostTcp,
    ] {
        assert!(fallback_refusal_reason("tcp://*:0", "", locality, 1).is_some());
        assert!(fallback_refusal_reason("tcp://127.0.0.1:0", "", locality, 1).is_some());
        assert!(
            fallback_refusal_reason("tcp://127.0.0.1:5557", "tcp://*:0", locality, 1).is_some()
        );
    }

    assert!(fallback_refusal_reason(
        "tcp://127.0.0.1:5557",
        "tcp://127.0.0.1:6557",
        EndpointLocality::LoopbackTcp,
        2,
    )
    .is_none());
    assert!(
        fallback_refusal_reason("tcp://*:5557", "", EndpointLocality::LoopbackTcp, 2).is_some()
    );
}

#[tokio::test]
async fn kvcr_all_blocks_cleared_does_not_skip_start_replay() {
    let mut lab = start_lab(100, true).await;
    let kvcr_clear = rmp_serde::to_vec_named(&serde_json::json!([2.0, [
        {"type": "AllBlocksCleared", "ownership": "kvcr"},
        {
            "type": "BlockStored",
            "block_hashes": [20],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");

    let mut requested = None;
    let router = lab.router.as_mut().expect("router");
    for _ in 0..250 {
        lab.publisher
            .send(golden::frame(b"kv", 2, &kvcr_clear))
            .await
            .expect("publish");
        if let Ok(Ok(request)) = timeout(Duration::from_millis(20), router.recv()).await {
            requested = Some(replay_request_frames(&request, 0));
            break;
        }
        if lab.relay.counts().relayed >= 1 {
            break;
        }
    }
    let frames = match requested {
        Some(frames) => frames,
        None if lab.relay.counts().relayed >= 1 => {
            panic!("kvcr AllBlocksCleared must not skip recover_start replay")
        }
        None => panic!("the relay never saw sequence 2"),
    };
    lab.send_replay(
        &frames,
        &[
            (0, store_payload(0.0, &[10], None)),
            (1, store_payload(1.0, &[11], Some(10))),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().unknown_before_start, 0);
}

#[tokio::test]
async fn lag_refill_rejects_publisher_restart_when_new_incarnation_reaches_sent() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(2));
    let mut lab = start_rank_lab(1, 100).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[10], None)).await;
    lab.publish(0, 2, &store_payload(2.0, &[20], Some(10)))
        .await;
    wait_relayed(&lab.relay, 3).await;

    let mut live = lab.subscribe(0).expect("live");
    assert_eq!(
        tagged(&mut live, 3).await,
        vec![(Some(0), 0), (Some(0), 1), (Some(0), 2)]
    );

    lab.publish(0, 0, &store_payload(3.0, &[30], None)).await;
    lab.publish(0, 1, &store_payload(4.0, &[31], None)).await;
    lab.publish(0, 2, &store_payload(5.0, &[32], None)).await;
    lab.publish(0, 3, &store_payload(6.0, &[33], None)).await;
    wait_relayed(&lab.relay, 7).await;

    let status = read_error(&mut live).await;
    assert_eq!(
        status.code(),
        tonic::Code::DataLoss,
        "lag refill across publisher restart must return DATA_LOSS"
    );
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
}

#[tokio::test]
async fn kvcr_clear_before_unowned_clear_at_cursor_still_restarts() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;

    let mut live = lab.subscribe(0).expect("window");
    assert_eq!(read(&mut live).await.sequence_number, 0);

    let mixed_clear = rmp_serde::to_vec_named(&serde_json::json!([2.0, [
        {"type": "AllBlocksCleared", "ownership": "kvcr"},
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [30],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    lab.publish(0, &mixed_clear).await;
    lab.publish(1, &store_payload(3.0, &[31], Some(30))).await;

    let status = read_error(&mut live).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let mut fresh = lab.subscribe(0).expect("new incarnation");
    let first = read(&mut fresh).await;
    assert_eq!(first.sequence_number, 0);
    assert!(is_cleared(&first.events[0]));
    assert_eq!(stored_hashes(&first), vec![(None, vec![30])]);
    let second = read(&mut fresh).await;
    assert_eq!(second.sequence_number, 1);
    assert_eq!(stored_hashes(&second), vec![(Some(30), vec![31])]);
}

#[tokio::test]
async fn malformed_kvcr_event_before_unowned_clear_at_cursor_still_restarts() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;

    let mut live = lab.subscribe(0).expect("window");
    assert_eq!(read(&mut live).await.sequence_number, 0);

    let bad_kvcr_remove = rmp_serde::to_vec_named(&serde_json::json!([2.0, [
        {
            "type": "BlockRemoved",
            "block_hashes": [1],
            "medium": "GPU",
            "group_idx": -1,
            "ownership": "kvcr",
        },
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [30],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    lab.publish(0, &bad_kvcr_remove).await;
    lab.publish(1, &store_payload(3.0, &[31], Some(30))).await;

    let status = read_error(&mut live).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let mut second_live = lab.subscribe(0).expect("new incarnation");
    let first = read(&mut second_live).await;
    assert_eq!(first.sequence_number, 0);
    assert!(is_cleared(&first.events[0]));
    assert_eq!(stored_hashes(&first), vec![(None, vec![30])]);
    let second = read(&mut second_live).await;
    assert_eq!(second.sequence_number, 1);
    assert_eq!(stored_hashes(&second), vec![(Some(30), vec![31])]);

    let bad_kvcr_stores = rmp_serde::to_vec_named(&serde_json::json!([4.0, [
        {
            "type": "BlockStored",
            "block_hashes": [2],
            "parent_block_hash": "bad",
            "token_ids": [1, 2],
            "block_size": 2,
            "medium": "GPU",
            "ownership": "kvcr",
        },
        {
            "type": "BlockStored",
            "block_hashes": [true],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "medium": "GPU",
            "ownership": "kvcr",
        },
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [40],
            "parent_block_hash": null,
            "token_ids": [3, 4],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    lab.publish(1, &bad_kvcr_stores).await;

    let status = read_error(&mut second_live).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    wait_relayed(&lab.relay, 4).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 2);

    let mut third_live = lab.subscribe(0).expect("second restart incarnation");
    let restarted = read(&mut third_live).await;
    assert_eq!(restarted.sequence_number, 1);
    assert!(is_cleared(&restarted.events[0]));
    assert_eq!(stored_hashes(&restarted), vec![(None, vec![40])]);
}

#[tokio::test]
async fn kvcr_invalid_group_idx_before_unowned_clear_at_cursor_still_restarts() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;

    let mut live = lab.subscribe(0).expect("window");
    assert_eq!(read(&mut live).await.sequence_number, 0);

    let restart_batch = rmp_serde::to_vec_named(&serde_json::json!([2.0, [
        {
            "type": "BlockStored",
            "block_hashes": [98],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": u32::MAX,
            "ownership": "kvcr",
        },
        {
            "type": "BlockRemoved",
            "block_hashes": [99],
            "medium": "GPU",
            "group_idx": u32::MAX,
            "ownership": "kvcr",
        },
        {
            "type": "BlockRemoved",
            "block_hashes": [100],
            "medium": "GPU",
            "group_idx": -1,
            "ownership": "kvcr",
        },
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [30],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    lab.publish(0, &restart_batch).await;
    lab.publish(1, &store_payload(3.0, &[31], Some(30))).await;

    let status = read_error(&mut live).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let mut fresh = lab.subscribe(0).expect("new incarnation");
    let first = read(&mut fresh).await;
    assert_eq!(first.sequence_number, 0);
    assert!(is_cleared(&first.events[0]));
    assert_eq!(stored_hashes(&first), vec![(None, vec![30])]);
    let second = read(&mut fresh).await;
    assert_eq!(second.sequence_number, 1);
    assert_eq!(stored_hashes(&second), vec![(Some(30), vec![31])]);
}

#[tokio::test]
async fn stale_restart_broadcast_does_not_end_newer_subscriber() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    lab.publish(1, &store_payload(1.0, &[10], None)).await;
    wait_relayed(&lab.relay, 2).await;

    lab.publish(0, &store_payload(2.0, &[20], None)).await;
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let mut stream = lab.subscribe(0).expect("new incarnation");
    assert_eq!(read(&mut stream).await.sequence_number, 0);

    let _ = lab.relay.live.send(Live::Restart { generation: 1 });
    lab.publish(1, &store_payload(3.0, &[21], Some(20))).await;
    assert_eq!(read(&mut stream).await.sequence_number, 1);

    let _ = lab.relay.live.send(Live::Restart { generation: 2 });
    assert_eq!(read_error(&mut stream).await.code(), tonic::Code::DataLoss);
}

#[tokio::test]
async fn owned_clear_after_kvcr_event_at_cursor_is_duplicate_not_restart() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;

    let mut live = lab.subscribe(0).expect("window");
    let primed = read(&mut live).await;
    assert_eq!(primed.sequence_number, 0);
    let duplicates_before = lab.relay.counts().live_duplicates;

    let after_kvcr = rmp_serde::to_vec_named(&serde_json::json!([2.0, [
        {
            "type": "BlockRemoved",
            "block_hashes": [99],
            "medium": "GPU",
            "ownership": "kvcr",
        },
        {"type": "AllBlocksCleared", "ownership": "engine"},
        {
            "type": "BlockStored",
            "block_hashes": [30],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    let leading_owned = rmp_serde::to_vec_named(&serde_json::json!([2.5, [
        {"type": "AllBlocksCleared", "ownership": "engine"},
        {
            "type": "BlockStored",
            "block_hashes": [30],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    lab.publish(0, &after_kvcr).await;
    lab.publish(0, &leading_owned).await;
    lab.publish(1, &store_payload(3.0, &[31], None)).await;

    let next = read(&mut live).await;
    assert_eq!(next.sequence_number, 1);
    assert_eq!(stored_hashes(&next), vec![(None, vec![31])]);
    assert_eq!(lab.relay.counts().publisher_restarts, 0);
    assert!(lab.relay.counts().live_duplicates >= duplicates_before + 2);

    let mut fresh = lab.subscribe(0).expect("original window");
    let first = read(&mut fresh).await;
    assert_eq!(first.sequence_number, 0);
    assert_eq!(first.events, primed.events);
    let second = read(&mut fresh).await;
    assert_eq!(second.sequence_number, 1);
    assert_eq!(stored_hashes(&second), vec![(None, vec![31])]);
}

#[tokio::test]
async fn owned_clear_before_unowned_clear_at_cursor_still_restarts() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;

    let mut live = lab.subscribe(0).expect("window");
    assert_eq!(read(&mut live).await.sequence_number, 0);

    let mixed_clear = rmp_serde::to_vec_named(&serde_json::json!([2.0, [
        {"type": "AllBlocksCleared", "ownership": "engine"},
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [30],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    lab.publish(0, &mixed_clear).await;
    lab.publish(1, &store_payload(3.0, &[31], Some(30))).await;

    let status = read_error(&mut live).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let mut fresh = lab.subscribe(0).expect("new incarnation");
    let first = read(&mut fresh).await;
    assert_eq!(first.sequence_number, 0);
    assert!(is_cleared(&first.events[0]));
    assert!(is_cleared(&first.events[1]));
    assert_eq!(stored_hashes(&first), vec![(None, vec![30])]);
    let second = read(&mut fresh).await;
    assert_eq!(second.sequence_number, 1);
    assert_eq!(stored_hashes(&second), vec![(Some(30), vec![31])]);
}

#[tokio::test]
async fn queued_due_records_include_queue_wait_in_age_ms() {
    struct AgedRanks;
    impl LoadSource for AgedRanks {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad {
                running_requests: u32::try_from(dp_rank?).ok()? + 1,
                age_ms: 25,
                ..Default::default()
            })
        }
    }

    let lab = rank_lab(
        2,
        100,
        [
            Duration::from_millis(20),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ],
    )
    .await;
    lab.relay.set_load_source(Arc::new(AgedRanks));
    lab.relay.start();

    let mut stream = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("two-rank stream");
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    let first_age = record_of(&first).age_ms;
    assert!(
        (25..75).contains(&first_age),
        "first due record age should stay near 25ms (got {first_age})"
    );

    tokio::time::sleep(Duration::from_millis(120)).await;
    let second = read(&mut stream).await;
    assert_eq!(second.dp_rank, Some(1));
    assert!(
        record_of(&second).age_ms >= 125,
        "queued due record must include wait under backpressure: {second:?}"
    );
}

#[tokio::test]
async fn buffered_due_rank_age_excludes_earlier_rank_read_time() {
    struct SlowRank0;
    impl LoadSource for SlowRank0 {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let rank = dp_rank?;
            if rank == 0 {
                std::thread::sleep(Duration::from_millis(100));
            }
            Some(common::EngineLoad {
                running_requests: u32::try_from(rank).ok()? + 1,
                age_ms: if rank == 0 { 10 } else { 25 },
                ..Default::default()
            })
        }
    }

    let lab = rank_lab(
        2,
        100,
        [
            Duration::from_millis(20),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ],
    )
    .await;
    lab.relay.set_load_source(Arc::new(SlowRank0));
    lab.relay.start();

    let mut stream = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("two-rank stream");
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    let first_age = record_of(&first).age_ms;
    assert!(
        (10..50).contains(&first_age),
        "rank 0 due age should stay near 10ms (got {first_age})"
    );

    let second = read(&mut stream).await;
    assert_eq!(second.dp_rank, Some(1));
    let age_ms = record_of(&second).age_ms;
    assert!(
        age_ms < 75,
        "rank 1 due age_ms must not include rank 0's 100ms read delay (got {age_ms})"
    );

    let t0 = SlowRank0
        .load_sample(Some(1))
        .expect("rank 1 sample")
        .measured_at
        .expect("measured instant");
    let (_tx, rx) = broadcast::channel(16);
    let (slow_source, slow_installed) = load_slot(Some(Arc::new(SlowRank0)));
    let mut subscriber = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&lab.relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: slow_source,
        source_installed: slow_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: true,
        load_tick: Duration::from_millis(20),
        heartbeat_interval: Duration::from_millis(100),
        heartbeat_backoff: Duration::from_millis(300),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_millis(20)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    subscriber.queue_due_records(t0, true, None, &[], None);
    assert_eq!(subscriber.due.len(), 2);
    assert_eq!(
        subscriber.clocks[1].stamp_gate(t0 + Duration::from_millis(95)),
        StampGate::Skip,
        "rank 0's slow read must not skew rank 1's stamp floor"
    );
    assert!(
        subscriber
            .last_telemetry_at
            .get(&Some(1))
            .is_some_and(|&at| at >= t0 + Duration::from_millis(95)),
        "rank 0's slow read must not skew rank 1's telemetry timestamp"
    );

    let (_tx_evt, rx_evt) = broadcast::channel(16);
    let t_evt = SlowRank0
        .load_sample(Some(1))
        .expect("rank 1 sample")
        .measured_at
        .expect("measured instant");
    let (evt_source, evt_installed) = load_slot(Some(Arc::new(SlowRank0)));
    let mut evt_sub = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx: rx_evt,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::new(),
        ranks: vec![0],
        shared: Arc::clone(&lab.relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: evt_source,
        source_installed: evt_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(20),
        heartbeat_interval: Duration::from_millis(100),
        heartbeat_backoff: Duration::from_millis(300),
        clocks: vec![RankClock::new()],
        subscribed_at: t_evt,
        next_tick: Some(t_evt + Duration::from_millis(20)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let Stamped::Ready(first_load) = evt_sub.stamp_rank(Some(0)).await else {
        panic!("single-rank event should not defer");
    };
    assert!(first_load.is_some());
    assert_eq!(
        evt_sub.clocks[0].stamp_gate(t_evt + Duration::from_millis(95)),
        StampGate::Skip,
        "a slow event load read must not bypass the same-rank stamp floor"
    );
    assert!(
        evt_sub
            .last_telemetry_at
            .get(&Some(0))
            .is_some_and(|&at| at >= t_evt + Duration::from_millis(95)),
        "a slow event load read must record post-read telemetry time"
    );
}

#[tokio::test]
async fn subscriber_reemits_identical_positive_prefill_work_on_new_sample_instant() {
    struct PrefillSource(Mutex<Instant>);
    impl LoadSource for PrefillSource {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad {
                running_requests: 1,
                estimated_running_prefill_tokens: Some(1_000.0),
                estimated_prefill_token_rate: Some(2_000.0),
                ..Default::default()
            })
        }

        fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
            let at = *self.0.lock().unwrap_or_else(PoisonError::into_inner);
            self.load(dp_rank).map(|record| LoadSample {
                record,
                sampled_at: Some(at),
                measured_at: Some(tokio::time::Instant::now()),
            })
        }
    }

    let source = Arc::new(PrefillSource(Mutex::new(Instant::now())));
    let lab = rank_lab(
        1,
        100,
        [
            Duration::from_millis(20),
            Duration::from_secs(5),
            Duration::from_secs(10),
        ],
    )
    .await;
    lab.relay
        .set_load_source(Arc::clone(&source) as Arc<dyn LoadSource>);
    lab.relay.start();

    let mut stream = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("single-rank stream");
    let first = read(&mut stream).await;
    assert_eq!(
        record_of(&first).estimated_running_prefill_tokens,
        Some(1_000.0)
    );

    assert!(
        timeout(Duration::from_millis(100), stream.next())
            .await
            .is_err(),
        "same sample instant must stay deduplicated until heartbeat"
    );

    *source.0.lock().unwrap_or_else(PoisonError::into_inner) = Instant::now();
    let refreshed = timeout(Duration::from_millis(300), stream.next())
        .await
        .expect("new sample instant with identical positive work must emit on next tick")
        .expect("stream open")
        .expect("batch");
    assert_eq!(
        record_of(&refreshed).estimated_running_prefill_tokens,
        Some(1_000.0)
    );
}

#[tokio::test]
async fn first_due_record_includes_post_measurement_delay_in_age_ms() {
    struct SlowRank1;
    impl LoadSource for SlowRank1 {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let rank = dp_rank?;
            if rank == 1 {
                std::thread::sleep(Duration::from_millis(120));
            }
            Some(common::EngineLoad {
                running_requests: u32::try_from(rank).ok()? + 1,
                age_ms: if rank == 0 { 10 } else { 25 },
                ..Default::default()
            })
        }
    }

    let lab = rank_lab(
        2,
        100,
        [
            Duration::from_millis(20),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ],
    )
    .await;
    lab.relay.set_load_source(Arc::new(SlowRank1));
    lab.relay.start();

    let mut stream = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("two-rank stream");
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    let age_ms = record_of(&first).age_ms;
    assert!(
        age_ms >= 110,
        "rank 0 first due record must include delay after its measurement (got {age_ms})"
    );
}

#[tokio::test]
async fn tonic_encode_body_flushes_one_load_bearing_relay_batch_per_frame() {
    use std::{future::poll_fn, pin::Pin};

    use bytes::{Buf as _, Bytes};
    use prost::Message as _;
    use tonic::{
        codec::{EncodeBody, EncodeBuf, Encoder, SingleMessageCompressionOverride},
        codegen::Body as _,
    };

    struct BatchEncoder;
    impl Encoder for BatchEncoder {
        type Item = common::KvEventBatch;
        type Error = Status;

        fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
            item.encode(dst)
                .map_err(|err| Status::internal(err.to_string()))
        }
    }

    fn decode_frame(mut frame: Bytes) -> Vec<common::KvEventBatch> {
        let mut batches = Vec::new();
        while frame.has_remaining() {
            assert_eq!(frame.get_u8(), 0);
            let len = usize::try_from(frame.get_u32()).expect("len fits usize");
            batches.push(common::KvEventBatch::decode(frame.split_to(len)).expect("valid batch"));
        }
        batches
    }

    struct AgedRanks;
    impl LoadSource for AgedRanks {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad {
                running_requests: u32::try_from(dp_rank?).ok()? + 1,
                age_ms: 25,
                ..Default::default()
            })
        }
    }

    let lab = rank_lab(
        2,
        100,
        [
            Duration::from_millis(20),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ],
    )
    .await;
    lab.relay.set_load_source(Arc::new(AgedRanks));
    lab.relay.start();

    let stream = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("two-rank stream");
    let mut body: Pin<Box<EncodeBody<BatchEncoder, BoxStream<common::KvEventBatch>>>> =
        Box::pin(EncodeBody::new_server(
            BatchEncoder,
            stream,
            None,
            SingleMessageCompressionOverride::default(),
            None,
        ));

    let first_frame = timeout(
        Duration::from_secs(5),
        poll_fn(|cx| body.as_mut().poll_frame(cx)),
    )
    .await
    .expect("first frame timeout")
    .expect("stream open")
    .expect("first frame")
    .into_data()
    .expect("data frame");
    let first = decode_frame(first_frame);
    assert_eq!(
        first.len(),
        1,
        "tonic must flush rank 0 before polling rank 1 under backpressure"
    );
    assert_eq!(first[0].dp_rank, Some(0));

    tokio::time::sleep(Duration::from_millis(150)).await;
    let second_frame = timeout(
        Duration::from_secs(5),
        poll_fn(|cx| body.as_mut().poll_frame(cx)),
    )
    .await
    .expect("second frame timeout")
    .expect("stream open")
    .expect("second frame")
    .into_data()
    .expect("data frame");
    let second = decode_frame(second_frame);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].dp_rank, Some(1));
    assert!(
        record_of(&second[0]).age_ms >= 150,
        "queued rank 1 must include the 150ms backpressure wait (got {})",
        record_of(&second[0]).age_ms
    );

    // A standalone relay without a LoadSource (test-only; production installs LoadFromState)
    // carries no EngineLoad and still coalesces ready batches in tonic.
    let no_load = start_rank_lab(1, 8).await;
    no_load.relay.preload([
        common::KvEventBatch {
            sequence_number: 0,
            dp_rank: Some(0),
            ..Default::default()
        },
        common::KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            ..Default::default()
        },
    ]);
    let raw_stream = no_load.subscribe(0).expect("load-free stream");
    let mut raw_body: Pin<Box<EncodeBody<BatchEncoder, BoxStream<common::KvEventBatch>>>> =
        Box::pin(EncodeBody::new_server(
            BatchEncoder,
            raw_stream,
            None,
            SingleMessageCompressionOverride::default(),
            None,
        ));
    let coalesced = timeout(
        Duration::from_secs(5),
        poll_fn(|cx| raw_body.as_mut().poll_frame(cx)),
    )
    .await
    .expect("coalesced frame timeout")
    .expect("raw stream open")
    .expect("coalesced frame")
    .into_data()
    .expect("data frame");
    assert_eq!(
        decode_frame(coalesced).len(),
        2,
        "load-free KV event batches should keep coalescing in tonic without extra yields"
    );

    struct CountingRankLoads {
        running: [AtomicU64; 3],
        reads: [AtomicU64; 3],
    }

    impl LoadSource for CountingRankLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let slot = usize::try_from(dp_rank?).ok()?;
            self.reads.get(slot)?.fetch_add(1, Ordering::Relaxed);
            let running = u32::try_from(self.running.get(slot)?.load(Ordering::Relaxed)).ok()?;
            Some(common::EngineLoad {
                running_requests: running,
                age_ms: 25,
                ..Default::default()
            })
        }
    }

    let mixed_loads = Arc::new(CountingRankLoads {
        running: [AtomicU64::new(1), AtomicU64::new(2), AtomicU64::new(3)],
        reads: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
    });
    let mixed = rank_lab(
        3,
        16,
        [
            Duration::from_secs(10),
            Duration::from_secs(10),
            Duration::from_secs(10),
        ],
    )
    .await;
    tokio::time::pause();
    mixed
        .relay
        .set_load_source(Arc::clone(&mixed_loads) as Arc<dyn LoadSource>);
    mixed.relay.start();
    mixed.relay.preload([
        common::KvEventBatch {
            sequence_number: 0,
            dp_rank: Some(0),
            ..Default::default()
        },
        common::KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            ..Default::default()
        },
        common::KvEventBatch {
            sequence_number: 2,
            dp_rank: Some(0),
            ..Default::default()
        },
        common::KvEventBatch {
            sequence_number: 0,
            dp_rank: Some(1),
            ..Default::default()
        },
    ]);
    let mixed_stream = mixed
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("mixed stream");
    let mut mixed_body: Pin<Box<EncodeBody<BatchEncoder, BoxStream<common::KvEventBatch>>>> =
        Box::pin(EncodeBody::new_server(
            BatchEncoder,
            mixed_stream,
            None,
            SingleMessageCompressionOverride::default(),
            None,
        ));

    let m1 = decode_frame(
        poll_fn(|cx| mixed_body.as_mut().poll_frame(cx))
            .await
            .expect("mixed open")
            .expect("m1 frame")
            .into_data()
            .expect("m1 data"),
    );
    assert_eq!(m1.len(), 1);
    assert_eq!((m1[0].dp_rank, m1[0].sequence_number), (Some(0), 0));
    assert_eq!(record_of(&m1[0]).running_requests, 1);

    let m2 = decode_frame(
        poll_fn(|cx| mixed_body.as_mut().poll_frame(cx))
            .await
            .expect("mixed open")
            .expect("m2 frame")
            .into_data()
            .expect("m2 data"),
    );
    assert_eq!(
        m2.len(),
        2,
        "consecutive unstamped rank-0 replay batches must coalesce and flush before rank 1"
    );
    assert_eq!((m2[0].dp_rank, m2[0].sequence_number), (Some(0), 1));
    assert!(m2[0].load.is_none());
    assert_eq!((m2[1].dp_rank, m2[1].sequence_number), (Some(0), 2));
    assert!(m2[1].load.is_none());
    assert_eq!(
        mixed_loads.reads[1].load(Ordering::Relaxed),
        0,
        "rank 1 load must not be sampled until buffered unstamped bytes flush"
    );

    mixed_loads.running[1].store(9, Ordering::Relaxed);
    let m3 = decode_frame(
        poll_fn(|cx| mixed_body.as_mut().poll_frame(cx))
            .await
            .expect("mixed open")
            .expect("m3 frame")
            .into_data()
            .expect("m3 data"),
    );
    assert_eq!(m3.len(), 1);
    assert_eq!((m3[0].dp_rank, m3[0].sequence_number), (Some(1), 0));
    assert_eq!(record_of(&m3[0]).running_requests, 9);
    assert_eq!(mixed_loads.reads[1].load(Ordering::Relaxed), 1);

    for (rank, seq) in [(1, 1), (1, 2), (2, 0)] {
        emit_batch(
            &mixed.relay,
            &common::KvEventBatch {
                sequence_number: seq,
                dp_rank: Some(rank),
                ..Default::default()
            },
        );
    }

    let m4 = decode_frame(
        poll_fn(|cx| mixed_body.as_mut().poll_frame(cx))
            .await
            .expect("mixed open")
            .expect("m4 frame")
            .into_data()
            .expect("m4 data"),
    );
    assert_eq!(
        m4.len(),
        2,
        "consecutive unstamped rank-1 live batches must coalesce and flush before rank 2"
    );
    assert_eq!((m4[0].dp_rank, m4[0].sequence_number), (Some(1), 1));
    assert!(m4[0].load.is_none());
    assert_eq!((m4[1].dp_rank, m4[1].sequence_number), (Some(1), 2));
    assert!(m4[1].load.is_none());
    assert_eq!(
        mixed_loads.reads[2].load(Ordering::Relaxed),
        0,
        "rank 2 load must not be sampled until buffered unstamped live bytes flush"
    );

    mixed_loads.running[2].store(11, Ordering::Relaxed);
    let m5 = decode_frame(
        poll_fn(|cx| mixed_body.as_mut().poll_frame(cx))
            .await
            .expect("mixed open")
            .expect("m5 frame")
            .into_data()
            .expect("m5 data"),
    );
    assert_eq!(m5.len(), 1);
    assert_eq!((m5[0].dp_rank, m5[0].sequence_number), (Some(2), 0));
    assert_eq!(record_of(&m5[0]).running_requests, 11);
    assert_eq!(mixed_loads.reads[2].load(Ordering::Relaxed), 1);
}

#[tokio::test(start_paused = true)]
async fn tonic_encode_body_flushes_unstamped_batches_before_due_load_only_records() {
    use std::{future::poll_fn, pin::Pin};

    use bytes::{Buf as _, Bytes};
    use prost::Message as _;
    use tonic::{
        codec::{EncodeBody, SingleMessageCompressionOverride},
        codegen::Body as _,
    };

    fn decode_frame(mut frame: Bytes) -> Vec<common::KvEventBatch> {
        let mut batches = Vec::new();
        while frame.has_remaining() {
            assert_eq!(frame.get_u8(), 0);
            let len = usize::try_from(frame.get_u32()).expect("len fits usize");
            batches.push(common::KvEventBatch::decode(frame.split_to(len)).expect("valid batch"));
        }
        batches
    }

    struct TrackedLoads {
        running: [AtomicU64; 2],
        reads: [AtomicU64; 2],
    }

    impl LoadSource for TrackedLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let slot = usize::try_from(dp_rank?).ok()?;
            self.reads.get(slot)?.fetch_add(1, Ordering::Relaxed);
            let running = u32::try_from(self.running.get(slot)?.load(Ordering::Relaxed)).ok()?;
            Some(common::EngineLoad {
                running_requests: running,
                ..Default::default()
            })
        }
    }

    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });

    let encoded = |rank: i32, seq: u64| {
        EncodedBatch::new(&common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            ..Default::default()
        })
    };

    let loads = Arc::new(TrackedLoads {
        running: [AtomicU64::new(1), AtomicU64::new(2)],
        reads: [AtomicU64::new(0), AtomicU64::new(0)],
    });
    let (_tx, rx) = broadcast::channel(16);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut tick_sub = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::from([encoded(1, 2)]),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::from([(Some(0), 1), (Some(1), 1)]),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    tick_sub.clocks[1].sent(&common::EngineLoad::default(), None, t0);
    let tick_stream: BoxStream<WireKvEventBatch> =
        Box::pin(stream::unfold(tick_sub, |mut sub| async move {
            sub.next().await.map(|item| (item, sub))
        }));
    let mut tick_body: Pin<
        Box<EncodeBody<crate::servicer::KvEventEncoder, BoxStream<WireKvEventBatch>>>,
    > = Box::pin(EncodeBody::new_server(
        crate::servicer::KvEventEncoder,
        tick_stream,
        None,
        SingleMessageCompressionOverride::default(),
        None,
    ));

    let t1 = decode_frame(
        poll_fn(|cx| tick_body.as_mut().poll_frame(cx))
            .await
            .expect("tick open")
            .expect("t1")
            .into_data()
            .expect("t1 data"),
    );
    assert_eq!(
        t1.len(),
        1,
        "expired Waited::Tick must flush buffered unstamped batch before sampling"
    );
    assert_eq!((t1[0].dp_rank, t1[0].sequence_number), (Some(1), 2));
    assert!(t1[0].load.is_none());
    assert_eq!(loads.reads[0].load(Ordering::Relaxed), 0);

    loads.running[0].store(17, Ordering::Relaxed);
    let t2 = decode_frame(
        poll_fn(|cx| tick_body.as_mut().poll_frame(cx))
            .await
            .expect("tick open")
            .expect("t2")
            .into_data()
            .expect("t2 data"),
    );
    assert_eq!(t2.len(), 1);
    assert!(load_only_marker(&t2[0]));
    assert_eq!((t2[0].dp_rank, t2[0].sequence_number), (Some(0), 1));
    assert_eq!(record_of(&t2[0]).running_requests, 17);
    assert_eq!(loads.reads[0].load(Ordering::Relaxed), 1);

    let loads2 = Arc::new(TrackedLoads {
        running: [AtomicU64::new(4), AtomicU64::new(5)],
        reads: [AtomicU64::new(0), AtomicU64::new(0)],
    });
    let (_tx2, rx2) = broadcast::channel(16);
    let t_now = tokio::time::Instant::now();
    let (source2, source_installed2) = load_slot(Some(Arc::clone(&loads2) as Arc<dyn LoadSource>));
    let mut refresh_sub = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::from([encoded(0, 2), encoded(1, 2)]),
        refilled: false,
        pending_live: None,
        rx: rx2,
        generation: 0,
        incarnation: 0,
        sent: BTreeMap::from([(Some(0), 1), (Some(1), 1)]),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: source2,
        source_installed: source_installed2,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t_now,
        next_tick: Some(t_now + Duration::from_secs(1)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    refresh_sub.clocks[0].sent(&common::EngineLoad::default(), None, t_now);
    let suppressed = refresh_sub
        .next()
        .await
        .expect("suppressed batch")
        .expect("suppressed ok");
    let suppressed_decoded = wire_to_batch(suppressed.clone());
    assert_eq!(
        (
            suppressed_decoded.dp_rank,
            suppressed_decoded.sequence_number
        ),
        (Some(0), 2)
    );
    assert!(suppressed_decoded.load.is_none());
    assert!(refresh_sub.has_unstamped_buffered);
    tokio::time::advance(Duration::from_millis(20)).await;
    let refresh_stream: BoxStream<WireKvEventBatch> = Box::pin(
        stream::iter([Ok(suppressed)]).chain(stream::unfold(refresh_sub, |mut sub| async move {
            sub.next().await.map(|item| (item, sub))
        })),
    );
    let mut refresh_body: Pin<
        Box<EncodeBody<crate::servicer::KvEventEncoder, BoxStream<WireKvEventBatch>>>,
    > = Box::pin(EncodeBody::new_server(
        crate::servicer::KvEventEncoder,
        refresh_stream,
        None,
        SingleMessageCompressionOverride::default(),
        None,
    ));

    let r1 = decode_frame(
        poll_fn(|cx| refresh_body.as_mut().poll_frame(cx))
            .await
            .expect("refresh open")
            .expect("r1")
            .into_data()
            .expect("r1 data"),
    );
    assert_eq!(
        r1.len(),
        1,
        "overdue trailing refresh must flush buffered unstamped batch before sampling"
    );
    assert_eq!((r1[0].dp_rank, r1[0].sequence_number), (Some(0), 2));
    assert!(r1[0].load.is_none());
    assert_eq!(loads2.reads[0].load(Ordering::Relaxed), 0);

    loads2.running[0].store(23, Ordering::Relaxed);
    let r2 = decode_frame(
        poll_fn(|cx| refresh_body.as_mut().poll_frame(cx))
            .await
            .expect("refresh open")
            .expect("r2")
            .into_data()
            .expect("r2 data"),
    );
    assert_eq!(r2.len(), 1);
    assert!(load_only_marker(&r2[0]));
    assert_eq!((r2[0].dp_rank, r2[0].sequence_number), (Some(0), 2));
    assert_eq!(record_of(&r2[0]).running_requests, 23);
    assert_eq!(loads2.reads[0].load(Ordering::Relaxed), 1);

    let r3 = decode_frame(
        poll_fn(|cx| refresh_body.as_mut().poll_frame(cx))
            .await
            .expect("refresh open")
            .expect("r3")
            .into_data()
            .expect("r3 data"),
    );
    assert_eq!(r3.len(), 1);
    assert_eq!((r3[0].dp_rank, r3[0].sequence_number), (Some(1), 2));
    assert_eq!(record_of(&r3[0]).running_requests, 5);
}

#[tokio::test]
async fn due_records_include_construction_delay_after_measurement_in_age_ms() {
    struct SlowBuild;
    impl LoadSource for SlowBuild {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let rank = dp_rank?;
            Some(common::EngineLoad {
                running_requests: u32::try_from(rank).ok()? + 1,
                age_ms: if rank == 0 { 10 } else { 25 },
                ..Default::default()
            })
        }

        fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
            let measured_at = tokio::time::Instant::now();
            std::thread::sleep(Duration::from_millis(80));
            self.load(dp_rank).map(|record| LoadSample {
                record,
                sampled_at: None,
                measured_at: Some(measured_at),
            })
        }
    }

    let lab = rank_lab(
        2,
        100,
        [
            Duration::from_millis(20),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ],
    )
    .await;
    lab.relay.set_load_source(Arc::new(SlowBuild));
    lab.relay.start();

    let mut stream = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("two-rank stream");
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    let first_age = record_of(&first).age_ms;
    assert!(
        first_age >= 150,
        "rank 0 due record must include its own and rank 1's 80ms construction delay (got {first_age})"
    );

    let second = read(&mut stream).await;
    assert_eq!(second.dp_rank, Some(1));
    let second_age = record_of(&second).age_ms;
    assert!(
        second_age >= 95,
        "rank 1 due record must include its 80ms construction delay after measurement (got {second_age})"
    );
}

struct ClosableLoads {
    alive: AtomicBool,
    closed_tx: watch::Sender<bool>,
}

impl LoadSource for ClosableLoads {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        self.alive
            .load(Ordering::Acquire)
            .then(|| common::EngineLoad {
                running_requests: 4,
                waiting_requests: 1,
                token_usage: 0.5,
                ..common::EngineLoad::default()
            })
    }

    fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
        Some(self.closed_tx.subscribe())
    }
}

#[tokio::test(start_paused = true)]
async fn terminal_engine_disconnect_terminates_open_kv_event_stream_without_heartbeats() {
    use tonic::Code;

    let (closed_tx, _) = watch::channel(false);
    let source = Arc::new(ClosableLoads {
        alive: AtomicBool::new(true),
        closed_tx,
    });
    let make_relay = |history_batches| {
        let relay = KvEventRelay::new(RelayConfig {
            sources: vec![RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:0".to_string(),
                replay_endpoint: None,
                topic: None,
            }],
            topic: "kv".to_string(),
            history_batches,
            history_bytes: 64 << 20,
            replay_timeout: Duration::from_secs(2),
            replay_idle: Duration::from_millis(250),
            load_tick: Duration::from_millis(20),
            heartbeat_interval: Duration::from_millis(80),
            heartbeat_backoff: Duration::from_millis(200),
        });
        relay.set_load_source(Arc::clone(&source) as Arc<dyn LoadSource>);
        relay
    };
    let relay = make_relay(100);

    let mut with_pre_batch = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("stream with pre-batch loads");
    let mut without_pre_batch = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("stream without pre-batch loads");

    let initial = read(&mut with_pre_batch).await;
    assert_eq!(record_of(&initial).running_requests, 4);
    let beat = read(&mut with_pre_batch).await;
    assert!(record_of(&beat).load_only);

    let building_relay = make_relay(2);
    building_relay.preload(ranked_batches(1, 4, 1));
    let (_done, _build) = {
        let mut shared = building_relay.shared.global();
        let unknown_before = building_relay.shared.rank(0).unknown_before();
        let (done, built) = watch::channel(None);
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::from([(
                Some(0),
                RankCut {
                    through: 4,
                    unknown_before,
                },
            )]),
            generation: shared.generation,
            timestamp: 0.0,
            built,
        });
        shared.snapshot_build = Arc::downgrade(&build);
        (done, build)
    };
    let mut building = building_relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("stream waiting on snapshot build");

    {
        let with_next = with_pre_batch.next();
        let without_next = without_pre_batch.next();
        let building_next = building.next();
        tokio::pin!(with_next, without_next, building_next);
        assert!(
            futures::poll!(with_next.as_mut()).is_pending(),
            "with_pre_batch must yield once before entering its wait"
        );
        assert!(
            futures::poll!(with_next.as_mut()).is_pending(),
            "with_pre_batch must enter its wait before disconnect"
        );
        assert!(
            futures::poll!(without_next.as_mut()).is_pending(),
            "without_pre_batch must enter its wait before disconnect"
        );
        assert!(
            futures::poll!(building_next.as_mut()).is_pending(),
            "building stream must enter its snapshot wait before disconnect"
        );

        let dead_at = tokio::time::Instant::now();
        source.alive.store(false, Ordering::Release);
        source.closed_tx.send_replace(true);

        for (label, next) in [
            ("with_pre_batch", with_next),
            ("without_pre_batch", without_next),
            ("building", building_next),
        ] {
            let err = timeout(Duration::from_secs(2), next)
                .await
                .unwrap_or_else(|_| panic!("{label} stream hung after disconnect"))
                .expect("error item")
                .expect_err("stream must end with Unavailable");
            assert_eq!(err.code(), Code::Unavailable, "{label}");
            assert_eq!(err.message(), "engine is not alive", "{label}");
            assert_eq!(dead_at.elapsed(), Duration::ZERO, "{label}");
        }
    }

    for (label, stream) in [
        ("with_pre_batch", &mut with_pre_batch),
        ("without_pre_batch", &mut without_pre_batch),
        ("building", &mut building),
    ] {
        assert!(stream.next().await.is_none(), "{label} ends after error");
    }

    let fresh = match relay.subscribe(common::SubscribeKvEventsRequest::default()) {
        Ok(_) => panic!("subscribe on dead engine must fail"),
        Err(status) => status,
    };
    assert_eq!(fresh.code(), Code::Unavailable);
    assert_eq!(fresh.message(), "engine is not alive");
}

#[tokio::test(start_paused = true)]
async fn late_load_source_disconnect_terminates_pending_snapshot_kv_event_stream() {
    use tonic::Code;

    let make_building_relay = || {
        let relay = KvEventRelay::new(RelayConfig {
            sources: vec![RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:0".to_string(),
                replay_endpoint: None,
                topic: None,
            }],
            topic: "kv".to_string(),
            history_batches: 2,
            history_bytes: 64 << 20,
            replay_timeout: Duration::from_secs(2),
            replay_idle: Duration::from_millis(250),
            load_tick: Duration::from_millis(20),
            heartbeat_interval: Duration::from_millis(80),
            heartbeat_backoff: Duration::from_millis(200),
        });
        relay.preload(ranked_batches(1, 4, 1));
        let hold = {
            let mut shared = relay.shared.global();
            let unknown_before = relay.shared.rank(0).unknown_before();
            let (done, built) = watch::channel(None);
            let build = Arc::new(SnapshotBuild {
                cuts: BTreeMap::from([(
                    Some(0),
                    RankCut {
                        through: 4,
                        unknown_before,
                    },
                )]),
                generation: shared.generation,
                timestamp: 0.0,
                built,
            });
            shared.snapshot_build = Arc::downgrade(&build);
            (done, build)
        };
        (relay, hold)
    };

    for poll_after_install in [false, true] {
        let (closed_tx, _) = watch::channel(false);
        let source = Arc::new(ClosableLoads {
            alive: AtomicBool::new(true),
            closed_tx,
        });
        let (relay, _hold) = make_building_relay();
        let mut stream = relay
            .subscribe(common::SubscribeKvEventsRequest::default())
            .expect("stream waiting on snapshot build before load source is installed");

        {
            let next = stream.next();
            tokio::pin!(next);
            assert!(
                futures::poll!(next.as_mut()).is_pending(),
                "stream must park in its snapshot wait before set_load_source"
            );

            relay.set_load_source(Arc::clone(&source) as Arc<dyn LoadSource>);
            if poll_after_install {
                assert!(
                    futures::poll!(next.as_mut()).is_pending(),
                    "alive late load source must keep stream parked on snapshot wait"
                );
            }

            let dead_at = tokio::time::Instant::now();
            source.alive.store(false, Ordering::Release);
            source.closed_tx.send_replace(true);

            let err = timeout(Duration::from_secs(2), next)
                .await
                .unwrap_or_else(|_| {
                    panic!(
                        "snapshot stream hung after late load source disconnect \
                         (poll_after_install={poll_after_install})"
                    )
                })
                .expect("error item")
                .expect_err("stream must end with Unavailable");
            assert_eq!(err.code(), Code::Unavailable);
            assert_eq!(err.message(), "engine is not alive");
            assert_eq!(dead_at.elapsed(), Duration::ZERO);
        }

        assert!(stream.next().await.is_none(), "stream ends after error");
    }
}

#[tokio::test(start_paused = true)]
async fn overdue_load_tick_runs_ahead_of_continuously_nonempty_live_receiver() {
    let relay = KvEventRelay::new(RelayConfig {
        sources: [0, 1]
            .into_iter()
            .map(|rank| RankSource {
                rank,
                endpoint: "tcp://127.0.0.1:0".to_string(),
                replay_endpoint: None,
                topic: None,
            })
            .collect(),
        topic: "kv".to_string(),
        history_batches: 100,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: Duration::from_millis(20),
        heartbeat_interval: Duration::from_millis(80),
        heartbeat_backoff: Duration::from_millis(200),
    });
    relay.set_load_source(Arc::new(RankedLoads));

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("two-rank stream");

    let initial_0 = read(&mut stream).await;
    let initial_1 = read(&mut stream).await;
    assert_eq!((initial_0.dp_rank, initial_1.dp_rank), (Some(0), Some(1)));

    tokio::time::advance(Duration::from_millis(100)).await;

    let rank0_batch = |seq| common::KvEventBatch {
        sequence_number: seq,
        timestamp: 1.0,
        events: Vec::new(),
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    };
    let mut next_seq = 1_u64;
    for _ in 0..4 {
        emit_batch(&relay, &rank0_batch(next_seq));
        next_seq += 1;
    }

    let mut saw_quiet_rank_heartbeat = false;
    let mut saw_live_rank0 = false;
    for _ in 0..6 {
        let batch = read(&mut stream).await;
        emit_batch(&relay, &rank0_batch(next_seq));
        next_seq += 1;
        if batch.dp_rank == Some(1) {
            assert!(load_only_marker(&batch), "{batch:?}");
            assert_eq!(record_of(&batch).running_requests, 2);
            saw_quiet_rank_heartbeat = true;
        } else if batch.dp_rank == Some(0) && !load_only_marker(&batch) {
            saw_live_rank0 = true;
        }
    }

    assert!(
        saw_quiet_rank_heartbeat,
        "overdue load tick must deliver quiet rank 1's heartbeat despite continuously nonempty rx"
    );
    assert!(
        saw_live_rank0,
        "live rank 0 batches must keep flowing once the overdue tick re-arms"
    );
}

#[tokio::test(start_paused = true)]
async fn slow_subscriber_sees_live_events_and_failure_between_overdue_heartbeat_rounds() {
    let relay = KvEventRelay::new(RelayConfig {
        sources: [0, 1]
            .into_iter()
            .map(|rank| RankSource {
                rank,
                endpoint: "tcp://127.0.0.1:0".to_string(),
                replay_endpoint: None,
                topic: None,
            })
            .collect(),
        topic: "kv".to_string(),
        history_batches: 100,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: Duration::from_millis(20),
        heartbeat_interval: Duration::from_millis(80),
        heartbeat_backoff: Duration::from_millis(200),
    });
    relay.set_load_source(Arc::new(RankedLoads));

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("two-rank stream");

    let initial_0 = read(&mut stream).await;
    let initial_1 = read(&mut stream).await;
    assert_eq!((initial_0.dp_rank, initial_1.dp_rank), (Some(0), Some(1)));

    let rank0_batch = |seq| common::KvEventBatch {
        sequence_number: seq,
        timestamp: 1.0,
        events: Vec::new(),
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    };
    emit_batch(&relay, &rank0_batch(1));
    emit_batch(&relay, &rank0_batch(2));
    let _ = relay.live.send(Live::Failed("publisher lost".to_string()));

    let mut live_seqs = Vec::new();
    let mut quiet_rank_heartbeats = 0_usize;
    let mut failure = None;
    for _ in 0..10 {
        tokio::time::advance(Duration::from_millis(250)).await;
        let next = timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("slow subscriber read timed out");
        match next {
            Some(Ok(batch)) => {
                if batch.dp_rank == Some(1) && load_only_marker(&batch) {
                    assert_eq!(record_of(&batch).running_requests, 2);
                    quiet_rank_heartbeats += 1;
                } else if batch.dp_rank == Some(0) && !load_only_marker(&batch) {
                    live_seqs.push(batch.sequence_number);
                }
            }
            Some(Err(status)) => {
                failure = Some(status);
                break;
            }
            None => panic!("stream ended without publisher failure"),
        }
    }

    assert_eq!(
        live_seqs,
        [1, 2],
        "slow subscriber must receive queued live KV batches between overdue heartbeat rounds"
    );
    assert!(
        quiet_rank_heartbeats >= 2,
        "overdue heartbeats for quiet rank 1 must still arrive between live turns"
    );
    let err = failure.expect("slow subscriber must observe queued publisher failure");
    assert_eq!(err.code(), tonic::Code::FailedPrecondition);
    assert!(err.message().contains("publisher lost"), "{err}");
}

#[tokio::test(start_paused = true)]
async fn replay_deadline_expires_on_paused_clock() {
    let (logs, _subscribed) = testing::thread_logs(tracing::Level::WARN);
    let endpoint = "tcp://127.0.0.1:1";
    let timeout = Duration::from_secs(10);
    let mut replay = Replay::new(endpoint, 0, None, timeout, Duration::from_secs(1));

    tokio::time::advance(timeout * REPLAY_BUDGET_TIMEOUTS).await;

    let page = replay.next_page().await.expect("deadline ends cleanly");
    assert!(page.is_none());
    assert!(!replay.complete());
    let lines = logs.lines_containing(endpoint);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("time budget"), "{}", lines[0]);
}

#[tokio::test(start_paused = true)]
async fn replay_page_bounds_wait_by_paused_clock_deadline() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let endpoint = format!("tcp://{}", listener.local_addr().expect("addr"));
    let timeout = Duration::from_secs(20);
    let budget = timeout * REPLAY_BUDGET_TIMEOUTS;
    let mut replay = Replay::new(&endpoint, 0, None, timeout, timeout);

    let start = tokio::time::Instant::now();
    tokio::time::advance(budget - Duration::from_secs(5)).await;

    let err = replay
        .next_page()
        .await
        .expect_err("connect times out at remaining budget");
    assert!(err.contains("in time"), "{err}");
    let elapsed = tokio::time::Instant::now().duration_since(start);
    assert!(
        elapsed >= budget && elapsed < budget + Duration::from_secs(1),
        "{elapsed:?}"
    );
    drop(listener);
}

#[tokio::test]
async fn a_lost_mid_stream_gap_marks_later_snapshots_partial_until_clear_or_restart() {
    let mut lab = start_lab(3, true).await;
    // Sequence 0 (BATCH1) carries AllBlocksCleared; it must not hide a later gap.
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;

    lab.publish(4, &batch2).await;
    lab.answer_replay(2, &[]).await;
    wait_relayed(&lab.relay, 3).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.publisher_gaps,
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.unknown_before_start,
        ),
        (1, 0, 2, 0),
        "{counts:?}"
    );

    let mut after_gap = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut after_gap).await;
    assert_eq!(chunk.sequence_number, 4);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(2),
        "mid-stream gap lost two batches"
    );
    drop(after_gap);

    for seq in 5..=7 {
        lab.publish(seq, &batch2).await;
    }
    wait_relayed(&lab.relay, 6).await;
    let mut after_eviction = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut after_eviction).await;
    assert_eq!(chunk.sequence_number, 7);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(2),
        "evicting the holes from history does not heal the partial live state"
    );
    drop(after_eviction);

    lab.publish(8, &cleared_payload()).await;
    wait_relayed(&lab.relay, 7).await;
    let mut after_clear = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut after_clear).await;
    assert_eq!(chunk.sequence_number, 8);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(0),
        "nothing lost before sequence 8's clear can remain live"
    );
    drop(after_clear);

    lab.publish(11, &batch2).await;
    lab.answer_replay(9, &[]).await;
    wait_relayed(&lab.relay, 8).await;
    let mut after_second_gap = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut after_second_gap).await;
    assert_eq!(chunk.sequence_number, 11);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(2),
        "the earlier clear must not mask a later lost gap"
    );
    drop(after_second_gap);

    lab.publish(0, &batch2).await;
    for seq in 1..=4 {
        lab.publish(seq, &batch2).await;
    }
    wait_relayed(&lab.relay, 13).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);
    let mut after_restart = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut after_restart).await;
    assert_eq!(chunk.sequence_number, 4);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(0),
        "a restarted publisher's complete incarnation is whole"
    );
}

#[tokio::test]
async fn a_recovered_mid_stream_gap_keeps_later_snapshots_whole() {
    let mut lab = start_lab(3, true).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;

    lab.publish(4, &batch2).await;
    lab.answer_replay(2, &[(2, batch2.clone()), (3, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 5).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.publisher_gaps,
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
        ),
        (1, 2, 0),
        "{counts:?}"
    );

    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 4);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(0),
        "every sequence in the gap was replayed"
    );
}

#[tokio::test]
async fn a_partial_mid_stream_replay_with_a_clear_only_counts_losses_after_the_clear() {
    let mut lab = start_lab(100, true).await;
    lab.prime().await;
    let batch2 = golden::bytes(golden::BATCH2);

    lab.publish(5, &batch2).await;
    lab.answer_replay(1, &[(3, cleared_payload()), (4, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 4).await;
    let mut after_healed_gap = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut after_healed_gap).await;
    assert_eq!(chunk.sequence_number, 5);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(0),
        "sequence 3 cleared the cache after 1..=2 were lost"
    );
    drop(after_healed_gap);

    lab.publish(10, &batch2).await;
    lab.answer_replay(6, &[(6, cleared_payload()), (7, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 7).await;
    let mut after_post_clear_loss = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut after_post_clear_loss).await;
    assert_eq!(chunk.sequence_number, 10);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(2),
        "sequences 8..=9 were lost after sequence 6's clear"
    );
}

#[tokio::test]
async fn a_mid_stream_loss_on_one_rank_marks_only_that_ranks_snapshot_chunks_partial() {
    let mut lab = start_rank_lab(2, 10).await;
    lab.prime().await;
    for seq in 1..=10 {
        lab.publish(0, seq, &store_payload(seq as f64, &[seq as i64 * 10], None))
            .await;
        lab.publish(
            1,
            seq,
            &store_payload(seq as f64, &[100 + seq as i64 * 10], None),
        )
        .await;
    }
    wait_relayed(&lab.relay, 22).await;

    let held = lab.subscribe(0).expect("a snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 1);

    lab.publish(0, 11, &store_payload(11.0, &[110], None)).await;
    lab.publish(1, 13, &store_payload(13.0, &[230], None)).await;
    wait_relayed(&lab.relay, 24).await;

    let mut fresh = lab.subscribe(0).expect("a fresh snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    let mut by_rank = BTreeMap::new();
    loop {
        let chunk = read(&mut fresh).await;
        let marker = chunk.snapshot.expect("a snapshot chunk");
        by_rank.insert(chunk.dp_rank, marker.unknown_before);
        if marker.index + 1 == marker.count {
            break;
        }
    }
    assert_eq!(by_rank, BTreeMap::from([(Some(0), 0), (Some(1), 2)]));
    drop(held);
}

#[tokio::test]
async fn a_held_snapshot_is_not_rejoined_across_a_lost_gap_with_the_same_unknown_count() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);

    let request = lab.publish_until_replay_requested(2, &batch2, 0).await;
    lab.send_replay(&request, &[]).await;
    wait_relayed(&lab.relay, 1).await;

    let mut held_partial = lab.subscribe(0).expect("a late-join snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 1);
    let held_chunk = read(&mut held_partial).await;
    assert_eq!(held_chunk.sequence_number, 2);
    assert_eq!(
        held_chunk
            .snapshot
            .as_ref()
            .map(|chunk| chunk.unknown_before),
        Some(2)
    );
    assert!(
        lab.relay.shared.global().snapshot_build.strong_count() > 0,
        "held_partial still keeps the snapshot build alive"
    );

    lab.publish(3, &cleared_payload()).await;
    wait_relayed(&lab.relay, 2).await;
    lab.publish(6, &batch2).await;
    lab.answer_replay(4, &[]).await;
    wait_relayed(&lab.relay, 3).await;

    let mut fresh = lab.subscribe(0).expect("a fresh snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 6);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(2)
    );
    drop(held_partial);
    drop(fresh);

    lab.publish(7, &cleared_payload()).await;
    wait_relayed(&lab.relay, 4).await;
    let mut held_whole = lab.subscribe(0).expect("a whole snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 3);
    let whole_chunk = read(&mut held_whole).await;
    assert_eq!(whole_chunk.sequence_number, 7);
    assert_eq!(
        whole_chunk
            .snapshot
            .as_ref()
            .map(|chunk| chunk.unknown_before),
        Some(0)
    );

    lab.publish(10, &cleared_payload()).await;
    lab.answer_replay(8, &[]).await;
    wait_relayed(&lab.relay, 5).await;

    let mut after_healed_gap = lab.subscribe(0).expect("a fresh whole snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 4);
    let chunk = read(&mut after_healed_gap).await;
    assert_eq!(chunk.sequence_number, 10);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(0)
    );
    drop(held_whole);
}

#[tokio::test]
async fn a_start_replay_with_an_interior_hole_marks_later_snapshots_partial() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);

    // Page 1 stops before the in-burst skip to 4 and retries from 2, where 2..=3 are missing.
    let first_request = lab.publish_until_replay_requested(5, &batch2, 0).await;
    lab.send_replay(
        &first_request,
        &[
            (0, batch2.clone()),
            (1, batch2.clone()),
            (4, batch2.clone()),
        ],
    )
    .await;
    let retry_request = lab.replay_requested(2).await;
    lab.send_replay(&retry_request, &[(4, batch2.clone()), (5, batch2.clone())])
        .await;
    wait_relayed(&lab.relay, 4).await;

    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.unknown_before_start,
            counts.publisher_gaps,
        ),
        (3, 2, 0, 0),
        "{counts:?}"
    );

    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 5);
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(2),
        "interior start-replay gap lost sequences 2..=3"
    );
}

#[tokio::test]
async fn a_large_lost_gap_clears_pre_gap_blocks_in_fresh_snapshot_while_keeping_threshold_losses() {
    let empty =
        |ts: f64| rmp_serde::to_vec_named(&serde_json::json!([ts, [], 0])).expect("encodes");
    let mut lab = start_lab(DEFAULT_HISTORY_BATCHES, true).await;

    // Late join makes complete_from_start() false; clear at 5 makes the cut at 10 whole.
    let start_req = lab.publish_until_replay_requested(2, &empty(2.0), 0).await;
    lab.send_replay(&start_req, &[]).await;
    wait_relayed(&lab.relay, 1).await;
    for seq in 3..=4 {
        lab.publish(seq, &empty(seq as f64)).await;
    }
    lab.publish(5, &cleared_payload()).await;
    for seq in 6..=9 {
        lab.publish(seq, &empty(seq as f64)).await;
    }
    lab.publish(10, &store_payload(10.0, &[42], None)).await;
    wait_relayed(&lab.relay, 9).await;

    let mut held = lab.subscribe(0).expect("held whole snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 1);
    let held_chunk = read(&mut held).await;
    assert_eq!(held_chunk.sequence_number, 10);
    assert_eq!(
        held_chunk
            .snapshot
            .as_ref()
            .map(|c| (c.blocks, c.unknown_before)),
        Some((1, 0))
    );
    assert_eq!(stored_hashes(&held_chunk), vec![(None, vec![42])]);

    lab.publish(1_036, &empty(1_036.0)).await;
    lab.answer_replay(11, &[]).await;
    wait_relayed(&lab.relay, 10).await;

    let mut fresh = lab.subscribe(0).expect("fresh degraded snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 1_036);
    assert_eq!(
        chunk
            .snapshot
            .as_ref()
            .map(|c| (c.blocks, c.unknown_before)),
        Some((0, 1_025)),
        "pre-gap block 42 must be cleared after 1,025 lost batches (> 1,024)"
    );
    assert!(stored_hashes(&chunk).is_empty());
    drop(fresh);
    drop(held);

    lab.publish(1_037, &store_payload(1_037.0, &[99], None))
        .await;
    wait_relayed(&lab.relay, 11).await;

    lab.publish(2_063, &empty(2_063.0)).await;
    lab.answer_replay(1_038, &[(2_062, empty(2_062.0))]).await;
    wait_relayed(&lab.relay, 13).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.gap_batches_recovered, counts.gap_batches_lost),
        (1, 2 + 1_025 + 1_024)
    );

    let mut kept = lab.subscribe(0).expect("snapshot after threshold loss");
    let chunk = read(&mut kept).await;
    assert_eq!(chunk.sequence_number, 2_063);
    assert_eq!(
        chunk
            .snapshot
            .as_ref()
            .map(|c| (c.blocks, c.unknown_before)),
        Some((1, 2_049)),
        "unrecovered loss of 1,024 batches keeps block 99 while adding 1,024 to unknown_before"
    );
    assert_eq!(stored_hashes(&chunk), vec![(None, vec![99])]);
}

#[tokio::test]
async fn a_large_lost_gap_on_one_rank_clears_only_that_rank_and_emits_a_degraded_chunk() {
    let empty =
        |ts: f64| rmp_serde::to_vec_named(&serde_json::json!([ts, [], 0])).expect("encodes");
    let mut lab = start_rank_lab(2, 2_000).await;
    lab.prime().await;

    // Hole at seq 1 on rank 1 makes complete_from_start() false; clear at 2 makes seq 10 whole.
    lab.publish(0, 1, &empty(1.0)).await;
    lab.publish(0, 2, &cleared_payload()).await;
    lab.publish(1, 2, &cleared_payload()).await;
    for seq in 3..=9 {
        lab.publish(0, seq, &empty(seq as f64)).await;
        lab.publish(1, seq, &empty(seq as f64)).await;
    }
    lab.publish(0, 10, &store_payload(10.0, &[100], None)).await;
    lab.publish(1, 10, &store_payload(10.0, &[200], None)).await;
    wait_relayed(&lab.relay, 21).await;

    let held = lab.subscribe(0).expect("held multi-rank snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 1);

    lab.publish(0, 11, &store_payload(11.0, &[110], None)).await;
    lab.publish(1, 1_036, &empty(1_036.0)).await;
    wait_relayed(&lab.relay, 23).await;

    let mut fresh = lab.subscribe(0).expect("fresh multi-rank snapshot");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    let mut by_rank = BTreeMap::new();
    loop {
        let chunk = read(&mut fresh).await;
        let marker = chunk.snapshot.expect("a snapshot chunk");
        by_rank.insert(
            chunk.dp_rank,
            (
                chunk.sequence_number,
                marker.unknown_before,
                stored_hashes(&chunk),
            ),
        );
        if marker.index + 1 == marker.count {
            break;
        }
    }
    assert_eq!(
        by_rank,
        BTreeMap::from([
            (Some(0), (11, 0, vec![(None, vec![100]), (None, vec![110])])),
            (Some(1), (1_036, 1_025, Vec::new())),
        ])
    );
    drop(held);
}

async fn prime_empty(lab: &mut Lab) {
    let empty = rmp_serde::to_vec_named(&serde_json::json!([0.0, [], 0])).expect("encodes");
    for _ in 0..250 {
        lab.publish(0, &empty).await;
        if lab.relay.counts().relayed >= 1 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the relay never saw sequence 0");
}

fn wire_batch_payload(ts: f64, events: serde_json::Value) -> Vec<u8> {
    rmp_serde::to_vec_named(&serde_json::json!([ts, events, 0])).expect("encodes")
}

#[tokio::test]
async fn a_large_lost_gap_clears_normalizer_kindless_removal_credits() {
    let mut lab = start_lab(DEFAULT_HISTORY_BATCHES, true).await;
    prime_empty(&mut lab).await;

    let kindless_g2 = wire_batch_payload(
        1.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [10],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 2,
            "kv_cache_spec_kind": null
        }]),
    );
    lab.publish(1, &kindless_g2).await;
    wait_relayed(&lab.relay, 2).await;

    // Lose 1,025 batches (2..=1_026), clearing both LiveState and Normalizer block credits.
    let post_gap = wire_batch_payload(
        1_027.0,
        serde_json::json!([
            {
                "type": "BlockStored",
                "block_hashes": [10],
                "parent_block_hash": null,
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
                "lora_id": null,
                "medium": "GPU",
                "group_idx": 0,
                "kv_cache_spec_kind": "full_attention"
            },
            {
                "type": "BlockStored",
                "block_hashes": [9],
                "parent_block_hash": null,
                "token_ids": [5, 6, 7, 8],
                "block_size": 4,
                "lora_id": null,
                "medium": "GPU",
                "group_idx": 2,
                "kv_cache_spec_kind": "sliding_window",
                "kv_cache_spec_sliding_window": 128
            }
        ]),
    );
    lab.publish(1_027, &post_gap).await;
    lab.answer_replay(2, &[]).await;
    wait_relayed(&lab.relay, 3).await;

    let mut live = lab.subscribe(1_027).expect("live subscription at 1_027");
    let remove_g2 = wire_batch_payload(
        1_028.0,
        serde_json::json!([{
            "type": "BlockRemoved",
            "block_hashes": [10],
            "medium": "GPU",
            "group_idx": 2
        }]),
    );
    lab.publish(1_028, &remove_g2).await;
    wait_relayed(&lab.relay, 4).await;

    let forwarded = read(&mut live).await;
    assert_eq!(forwarded.sequence_number, 1_028);
    assert_eq!(forwarded.events.len(), 1);
    let Some(kv_cache_event::Data::Removed(removed)) = &forwarded.events[0].data else {
        panic!("expected group-2 removal, got {:?}", forwarded.events);
    };
    assert_eq!(removed.block_hashes, vec![10]);
    assert_eq!(
        removed.group_idx,
        Some(2),
        "pre-gap kindless credit must not rewrite post-gap group-2 removal to ungrouped main"
    );

    let mut snap = lab.subscribe(0).expect("snapshot after removal");
    let chunk = read(&mut snap).await;
    assert!(chunk.snapshot.is_some());
    assert!(
        chunk.events.iter().any(|ev| matches!(
            &ev.data,
            Some(kv_cache_event::Data::Stored(s))
                if s.group_idx == Some(0)
                    && s.blocks.iter().any(|b| b.block_hash == 10)
        )),
        "fresh main copy of hash 10 must survive post-gap group-2 removal: {:?}",
        chunk.events
    );
}

#[tokio::test]
async fn a_large_lost_gap_suppresses_non_main_group_removals_until_readvertised() {
    use crate::kv_wire::DropReason;

    let mut lab = start_lab(DEFAULT_HISTORY_BATCHES, true).await;
    prime_empty(&mut lab).await;

    let advertise = wire_batch_payload(
        1.0,
        serde_json::json!([
            {
                "type": "BlockStored",
                "block_hashes": [10],
                "parent_block_hash": null,
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
                "lora_id": null,
                "medium": "GPU",
                "group_idx": 0,
                "kv_cache_spec_kind": "full_attention"
            },
            {
                "type": "BlockStored",
                "block_hashes": [9],
                "parent_block_hash": null,
                "token_ids": [5, 6, 7, 8],
                "block_size": 4,
                "lora_id": null,
                "medium": "GPU",
                "group_idx": 2,
                "kv_cache_spec_kind": "sliding_window",
                "kv_cache_spec_sliding_window": 128
            }
        ]),
    );
    lab.publish(1, &advertise).await;
    wait_relayed(&lab.relay, 2).await;

    // Lose 1,025 batches (2..=1_026) and store only main hash 1 afterward.
    let main_1 = wire_batch_payload(
        1_027.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [1],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 0,
            "kv_cache_spec_kind": "full_attention"
        }]),
    );
    lab.publish(1_027, &main_1).await;
    lab.answer_replay(2, &[]).await;
    wait_relayed(&lab.relay, 3).await;

    // Fresh subscriber receives only main hash 1 in its snapshot and does not know group 2.
    let mut fresh = lab.subscribe(0).expect("fresh snapshot subscriber");
    let snap_chunk = read(&mut fresh).await;
    assert!(snap_chunk.snapshot.is_some());
    assert_eq!(stored_hashes(&snap_chunk), vec![(None, vec![1])]);

    // A rejected group-2 store must leave kind-less group-2 removals suppressed.
    let malformed_and_remove = wire_batch_payload(
        1_028.0,
        serde_json::json!([
            {
                "type": "BlockStored",
                "block_hashes": [1],
                "parent_block_hash": "bad",
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
                "lora_id": null,
                "medium": "GPU",
                "group_idx": 2,
                "kv_cache_spec_kind": "sliding_window",
                "kv_cache_spec_sliding_window": 128
            },
            {
                "type": "BlockRemoved",
                "block_hashes": [1],
                "medium": "GPU",
                "group_idx": 2
            }
        ]),
    );
    lab.publish(1_028, &malformed_and_remove).await;
    wait_relayed(&lab.relay, 4).await;

    let batch_1028 = read(&mut fresh).await;
    assert_eq!(batch_1028.sequence_number, 1_028);
    assert!(
        batch_1028.events.is_empty(),
        "post-gap group-2 removal before re-advertisement must be suppressed: {:?}",
        batch_1028.events
    );
    let counts = lab.relay.wire_counts();
    assert_eq!(counts.dropped(DropReason::Malformed), 1);
    assert_eq!(counts.dropped(DropReason::NonMainAttentionGroup), 1);

    // Once a valid post-gap store re-advertises group 2, subsequent removals flow on group 2.
    let readvertise_and_remove = wire_batch_payload(
        1_029.0,
        serde_json::json!([
            {
                "type": "BlockStored",
                "block_hashes": [9],
                "parent_block_hash": null,
                "token_ids": [5, 6, 7, 8],
                "block_size": 4,
                "lora_id": null,
                "medium": "GPU",
                "group_idx": 2,
                "kv_cache_spec_kind": "sliding_window",
                "kv_cache_spec_sliding_window": 128
            },
            {
                "type": "BlockRemoved",
                "block_hashes": [1],
                "medium": "GPU",
                "group_idx": 2
            }
        ]),
    );
    lab.publish(1_029, &readvertise_and_remove).await;
    wait_relayed(&lab.relay, 5).await;

    let batch_1029 = read(&mut fresh).await;
    assert_eq!(batch_1029.sequence_number, 1_029);
    assert_eq!(batch_1029.events.len(), 2);
    assert!(matches!(
        &batch_1029.events[0].data,
        Some(kv_cache_event::Data::Stored(s))
            if s.group_idx == Some(2)
                && s.kv_cache_spec_kind.as_deref() == Some("sliding_window")
    ));
    assert!(matches!(
        &batch_1029.events[1].data,
        Some(kv_cache_event::Data::Removed(r)) if r.group_idx == Some(2)
    ));
}

#[tokio::test]
async fn post_gap_window_signal_is_preserved_across_subscribers_joining_around_first_main() {
    use rustc_hash::FxHashSet;

    use crate::kv_wire::{names_main, MAIN_ATTENTION_KINDS};

    let mut lab = start_lab(DEFAULT_HISTORY_BATCHES, true).await;
    prime_empty(&mut lab).await;

    let window_g1 = wire_batch_payload(
        1.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [9],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 1,
            "kv_cache_spec_kind": "sliding_window",
            "kv_cache_spec_sliding_window": 128
        }]),
    );
    lab.publish(1, &window_g1).await;
    wait_relayed(&lab.relay, 2).await;

    // Lose 1,025 batches (2..=1_026); clear_rank keeps group 1's window signal.
    let kindless_g2 = wire_batch_payload(
        1_027.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [1],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 2,
            "kv_cache_spec_kind": null
        }]),
    );
    lab.publish(1_027, &kindless_g2).await;
    lab.answer_replay(2, &[]).await;
    wait_relayed(&lab.relay, 3).await;

    let mut before_main = lab.subscribe(0).expect("subscriber before first main");
    let before_snap = read(&mut before_main).await;
    assert!(before_snap.snapshot.is_some());
    let stamped = before_snap
        .events
        .iter()
        .find_map(|ev| match &ev.data {
            Some(kv_cache_event::Data::Stored(s)) if s.blocks.iter().any(|b| b.block_hash == 1) => {
                Some(s)
            }
            _ => None,
        })
        .expect("hash 1 in pre-main snapshot");
    assert_eq!(stamped.group_idx, Some(1));
    assert_eq!(
        stamped.kv_cache_spec_kind.as_deref(),
        Some("sliding_window")
    );
    assert_eq!(stamped.kv_cache_spec_sliding_window, Some(128));

    let real_main = wire_batch_payload(
        1_028.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [2],
            "parent_block_hash": null,
            "token_ids": [5, 6, 7, 8],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 0,
            "kv_cache_spec_kind": "full_attention"
        }]),
    );
    lab.publish(1_028, &real_main).await;
    wait_relayed(&lab.relay, 4).await;

    let live_main = read(&mut before_main).await;
    assert_eq!(live_main.sequence_number, 1_028);

    let mut after_main = lab.subscribe(0).expect("subscriber after first main");
    let after_snap = read(&mut after_main).await;
    assert!(after_snap.snapshot.is_some());

    let replay_worker = |stream: &[&common::KvEventBatch]| {
        let mut main_shown = false;
        let mut main_signal_groups: Vec<u32> = Vec::new();
        let mut non_main_groups: FxHashSet<u32> = FxHashSet::default();
        let mut main_hits: FxHashSet<i64> = FxHashSet::default();
        let mut restarted = false;

        for batch in stream {
            for ev in &batch.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    if names_main(s.kv_cache_spec_kind.as_deref(), s.group_idx) && !main_shown {
                        main_shown = true;
                        if !main_signal_groups.is_empty() {
                            for g in std::mem::take(&mut main_signal_groups) {
                                non_main_groups.insert(g);
                            }
                            main_hits.clear();
                            restarted = true;
                        }
                    }
                }
            }
            for ev in &batch.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    if let (Some(kind), Some(g)) = (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                        if !MAIN_ATTENTION_KINDS.contains(&kind) {
                            let tokenful = !s.blocks.is_empty()
                                && s.blocks.iter().all(|b| !b.token_ids.is_empty());
                            if main_shown || !tokenful {
                                non_main_groups.insert(g);
                            } else if !main_signal_groups.contains(&g) {
                                main_signal_groups.push(g);
                            }
                        }
                    }
                }
            }
            for ev in &batch.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    let tokenful =
                        !s.blocks.is_empty() && s.blocks.iter().all(|b| !b.token_ids.is_empty());
                    let is_main = match (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                        (Some(kind), _) if MAIN_ATTENTION_KINDS.contains(&kind) => true,
                        (Some(_), Some(_)) => tokenful && !main_shown,
                        (Some(_), None) => false,
                        (None, Some(g)) => {
                            main_signal_groups.contains(&g) || !non_main_groups.contains(&g)
                        }
                        (None, None) => true,
                    };
                    if is_main && tokenful {
                        for b in &s.blocks {
                            main_hits.insert(b.block_hash);
                        }
                    }
                }
            }
        }
        (restarted, main_hits, non_main_groups)
    };

    let (before_restarted, before_hits, before_groups) = replay_worker(&[&before_snap, &live_main]);
    let (_, after_hits, after_groups) = replay_worker(&[&after_snap]);
    assert!(before_restarted);
    assert_eq!(before_hits, FxHashSet::from_iter([2]));
    assert_eq!(after_hits, before_hits);
    assert_eq!(before_groups, FxHashSet::from_iter([1]));
    assert_eq!(after_groups, before_groups);
}

#[tokio::test]
async fn a_large_lost_gap_preserves_parent_namespace_for_post_gap_children() {
    let mut lab = start_lab(DEFAULT_HISTORY_BATCHES, true).await;
    prime_empty(&mut lab).await;

    let mut live = lab.subscribe(0).expect("live subscriber");
    let _snap = read(&mut live).await;

    let salted_root = wire_batch_payload(
        1.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [1],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 0,
            "kv_cache_spec_kind": "full_attention",
            "extra_keys": [["tenant-a"]]
        }]),
    );
    lab.publish(1, &salted_root).await;
    wait_relayed(&lab.relay, 2).await;
    let batch_1 = read(&mut live).await;
    assert_eq!(batch_1.sequence_number, 1);

    // Lose 1,025 unrelated batches (2..=1_026); root 1 is still resident in the engine.
    let child_of_root = wire_batch_payload(
        1_027.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [2],
            "parent_block_hash": 1,
            "token_ids": [5, 6, 7, 8],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 0,
            "kv_cache_spec_kind": "full_attention"
        }]),
    );
    lab.publish(1_027, &child_of_root).await;
    lab.answer_replay(2, &[]).await;
    wait_relayed(&lab.relay, 3).await;

    let batch_1027 = read(&mut live).await;
    assert_eq!(batch_1027.sequence_number, 1_027);
    let child = batch_1027
        .events
        .iter()
        .find_map(|ev| match &ev.data {
            Some(kv_cache_event::Data::Stored(s)) => Some(s),
            _ => None,
        })
        .expect("child store forwarded");
    assert_eq!(
        child.cache_salt.as_deref(),
        Some("tenant-a"),
        "post-gap child must inherit its pre-gap parent's cache salt"
    );

    let mut fresh = lab.subscribe(0).expect("post-gap subscriber");
    let snap = read(&mut fresh).await;
    let snap_child = snap
        .events
        .iter()
        .find_map(|ev| match &ev.data {
            Some(kv_cache_event::Data::Stored(s)) if s.blocks.iter().any(|b| b.block_hash == 2) => {
                Some(s)
            }
            _ => None,
        })
        .expect("child in post-gap snapshot");
    assert_eq!(snap_child.cache_salt.as_deref(), Some("tenant-a"));
}

#[tokio::test]
async fn post_gap_migrated_window_copy_eviction_is_forwarded_without_restoring_pre_gap_credits() {
    let mut lab = start_lab(DEFAULT_HISTORY_BATCHES, true).await;
    prime_empty(&mut lab).await;

    let mut live = lab.subscribe(0).expect("live subscriber");
    let _snap = read(&mut live).await;

    let window_g1 = wire_batch_payload(
        1.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [10, 99],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 1,
            "kv_cache_spec_kind": "sliding_window",
            "kv_cache_spec_sliding_window": 128
        }]),
    );
    lab.publish(1, &window_g1).await;
    wait_relayed(&lab.relay, 2).await;
    let _ = read(&mut live).await;

    // Lose 1,025 batches (2..=1_026).
    let kindless_g2 = wire_batch_payload(
        1_027.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [10],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 2,
            "kv_cache_spec_kind": null
        }]),
    );
    lab.publish(1_027, &kindless_g2).await;
    lab.answer_replay(2, &[]).await;
    wait_relayed(&lab.relay, 3).await;
    let _ = read(&mut live).await;

    let full_g0 = wire_batch_payload(
        1_028.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [10],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 0,
            "kv_cache_spec_kind": "full_attention"
        }]),
    );
    lab.publish(1_028, &full_g0).await;
    wait_relayed(&lab.relay, 4).await;
    let _ = read(&mut live).await;

    // Evict migrated hash 10 alongside non-migrated pre-gap hash 99 in group 1.
    let remove_g1 = wire_batch_payload(
        1_029.0,
        serde_json::json!([{
            "type": "BlockRemoved",
            "block_hashes": [10, 99],
            "medium": "GPU",
            "group_idx": 1
        }]),
    );
    lab.publish(1_029, &remove_g1).await;
    wait_relayed(&lab.relay, 5).await;

    let batch_1029 = read(&mut live).await;
    assert_eq!(batch_1029.sequence_number, 1_029);
    assert_eq!(
        batch_1029.events.len(),
        1,
        "eviction of migrated group-1 copy must be forwarded: {:?}",
        batch_1029.events
    );
    match &batch_1029.events[0].data {
        Some(kv_cache_event::Data::Removed(r)) => {
            assert_eq!(r.group_idx, Some(1));
            assert_eq!(
                r.block_hashes,
                vec![10],
                "only migrated copy 10 should pass; pre-gap hash 99 stays suppressed"
            );
        }
        other => panic!("expected group-1 removal, got {other:?}"),
    }

    // Subsequent snapshot must retain only group 0's main copy, not the evicted migrated copy.
    let mut after = lab.subscribe(0).expect("post-eviction subscriber");
    let snap = read(&mut after).await;
    let stored_groups: Vec<(Option<u32>, Vec<i64>)> = snap
        .events
        .iter()
        .filter_map(|ev| match &ev.data {
            Some(kv_cache_event::Data::Stored(s)) => {
                Some((s.group_idx, s.blocks.iter().map(|b| b.block_hash).collect()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(stored_groups, vec![(Some(0), vec![10])]);

    // A duplicate group-1 eviction after the migrated copy is gone stays suppressed.
    let dup_remove_g1 = wire_batch_payload(
        1_030.0,
        serde_json::json!([{
            "type": "BlockRemoved",
            "block_hashes": [10],
            "medium": "GPU",
            "group_idx": 1
        }]),
    );
    lab.publish(1_030, &dup_remove_g1).await;
    wait_relayed(&lab.relay, 6).await;
    let batch_1030 = read(&mut live).await;
    assert!(
        batch_1030.events.is_empty(),
        "extra group-1 removal must stay suppressed: {:?}",
        batch_1030.events
    );
}

#[tokio::test]
async fn migrated_fallback_routes_source_group_eviction_to_migrated_window_group() {
    use rustc_hash::{FxHashMap, FxHashSet};

    use crate::kv_wire::{names_main, MAIN_ATTENTION_KINDS};

    let mut lab = start_lab(DEFAULT_HISTORY_BATCHES, true).await;
    prime_empty(&mut lab).await;

    let window_g1 = wire_batch_payload(
        1.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [9],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 1,
            "kv_cache_spec_kind": "sliding_window",
            "kv_cache_spec_sliding_window": 128
        }]),
    );
    lab.publish(1, &window_g1).await;
    wait_relayed(&lab.relay, 2).await;

    // Lose 1,025 batches (2..=1_026).
    let kindless_g2 = wire_batch_payload(
        1_027.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [10],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 2,
            "kv_cache_spec_kind": null
        }]),
    );
    lab.publish(1_027, &kindless_g2).await;
    lab.answer_replay(2, &[]).await;
    wait_relayed(&lab.relay, 3).await;

    // Fresh subscriber joins via snapshot after kindless group-2 store.
    let mut sub = lab.subscribe(0).expect("snapshot subscriber before main");
    let before_snap = read(&mut sub).await;
    assert!(before_snap.snapshot.is_some());

    let full_g0 = wire_batch_payload(
        1_028.0,
        serde_json::json!([{
            "type": "BlockStored",
            "block_hashes": [10],
            "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": 0,
            "kv_cache_spec_kind": "full_attention"
        }]),
    );
    lab.publish(1_028, &full_g0).await;
    wait_relayed(&lab.relay, 4).await;
    let live_1028 = read(&mut sub).await;
    assert_eq!(live_1028.sequence_number, 1_028);

    // Original group 2 evicts hash 10 after migration into group 1.
    let remove_g2 = wire_batch_payload(
        1_029.0,
        serde_json::json!([{
            "type": "BlockRemoved",
            "block_hashes": [10],
            "medium": "GPU",
            "group_idx": 2
        }]),
    );
    lab.publish(1_029, &remove_g2).await;
    wait_relayed(&lab.relay, 5).await;
    let live_1029 = read(&mut sub).await;
    assert_eq!(live_1029.sequence_number, 1_029);
    assert_eq!(live_1029.events.len(), 1, "{:?}", live_1029.events);
    match &live_1029.events[0].data {
        Some(kv_cache_event::Data::Removed(r)) => {
            assert_eq!(
                r.group_idx,
                Some(1),
                "group-2 eviction of migrated fallback must route to migrated group 1"
            );
            assert_eq!(r.block_hashes, vec![10]);
        }
        other => panic!("expected routed removal, got {other:?}"),
    }

    // Replay into gateway model: group 0's main copy must survive and group 1's copy must evict.
    let mut main_shown = false;
    let mut main_signal_groups: Vec<u32> = Vec::new();
    let mut non_main_groups: FxHashSet<u32> = FxHashSet::default();
    let mut main_copies: FxHashMap<i64, u32> = FxHashMap::default();
    let mut group_copies: FxHashMap<(u32, i64), u32> = FxHashMap::default();

    for batch in [&before_snap, &live_1028, &live_1029] {
        for ev in &batch.events {
            if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                if names_main(s.kv_cache_spec_kind.as_deref(), s.group_idx) && !main_shown {
                    main_shown = true;
                    if !main_signal_groups.is_empty() {
                        let signals = std::mem::take(&mut main_signal_groups);
                        for &g in &signals {
                            non_main_groups.insert(g);
                        }
                        if let [sole] = signals.as_slice() {
                            for (h, c) in main_copies.drain() {
                                *group_copies.entry((*sole, h)).or_insert(0) += c;
                            }
                        } else {
                            main_copies.clear();
                        }
                    }
                }
            }
        }
        for ev in &batch.events {
            if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                if let (Some(kind), Some(g)) = (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                    if !MAIN_ATTENTION_KINDS.contains(&kind) {
                        let tokenful = !s.blocks.is_empty()
                            && s.blocks.iter().all(|b| !b.token_ids.is_empty());
                        if main_shown || !tokenful {
                            non_main_groups.insert(g);
                        } else if !main_signal_groups.contains(&g) {
                            main_signal_groups.push(g);
                        }
                    }
                }
            }
        }
        for ev in &batch.events {
            match &ev.data {
                Some(kv_cache_event::Data::Stored(s)) => {
                    let tokenful =
                        !s.blocks.is_empty() && s.blocks.iter().all(|b| !b.token_ids.is_empty());
                    match (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                        (Some(kind), _) if MAIN_ATTENTION_KINDS.contains(&kind) => {
                            for b in &s.blocks {
                                *main_copies.entry(b.block_hash).or_insert(0) += 1;
                            }
                        }
                        (Some(_), Some(_)) if tokenful && !main_shown => {
                            for b in &s.blocks {
                                *main_copies.entry(b.block_hash).or_insert(0) += 1;
                            }
                        }
                        (Some(_), Some(g)) => {
                            for b in &s.blocks {
                                *group_copies.entry((g, b.block_hash)).or_insert(0) += 1;
                            }
                        }
                        (None, Some(g))
                            if non_main_groups.contains(&g) && !main_signal_groups.contains(&g) =>
                        {
                            for b in &s.blocks {
                                *group_copies.entry((g, b.block_hash)).or_insert(0) += 1;
                            }
                        }
                        (None, _) => {
                            for b in &s.blocks {
                                *main_copies.entry(b.block_hash).or_insert(0) += 1;
                            }
                        }
                        _ => {}
                    }
                }
                Some(kv_cache_event::Data::Removed(r)) => match r.group_idx {
                    Some(g) if non_main_groups.contains(&g) && !main_signal_groups.contains(&g) => {
                        for &h in &r.block_hashes {
                            if let Some(c) = group_copies.get_mut(&(g, h)) {
                                *c -= 1;
                                if *c == 0 {
                                    group_copies.remove(&(g, h));
                                }
                            }
                        }
                    }
                    _ => {
                        for &h in &r.block_hashes {
                            if let Some(c) = main_copies.get_mut(&h) {
                                *c -= 1;
                                if *c == 0 {
                                    main_copies.remove(&h);
                                }
                            }
                        }
                    }
                },
                _ => {}
            }
        }
    }

    assert_eq!(main_copies.get(&10).copied(), Some(1));
    assert!(group_copies.is_empty(), "group_copies={group_copies:?}");

    // Fresh snapshot after batch 1029 must agree: only group 0's main copy remains.
    let mut after = lab.subscribe(0).expect("post-removal subscriber");
    let after_snap = read(&mut after).await;
    let stored_groups: Vec<(Option<u32>, Vec<i64>)> = after_snap
        .events
        .iter()
        .filter_map(|ev| match &ev.data {
            Some(kv_cache_event::Data::Stored(s)) => {
                Some((s.group_idx, s.blocks.iter().map(|b| b.block_hash).collect()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(stored_groups, vec![(Some(0), vec![10])]);
}

#[test]
fn reserve_event_ids_batches_chunks_without_overlap() {
    let core = RelayCore::new(2, 16, 1 << 20);
    let mut r0 = (0, 0);
    let mut r1 = (0, 0);

    assert_eq!(core.reserve_event_ids(&mut r0, 0), 0);
    assert_eq!(r0, (0, 0));

    let first0 = core.reserve_event_ids(&mut r0, 10);
    let first1 = core.reserve_event_ids(&mut r1, 5);
    assert_eq!(first0, 0);
    assert_eq!(first1, EVENT_ID_CHUNK);
    assert_eq!(r0, (10, EVENT_ID_CHUNK));
    assert_eq!(r1, (EVENT_ID_CHUNK + 5, 2 * EVENT_ID_CHUNK));

    let near_end = core.reserve_event_ids(&mut r0, EVENT_ID_CHUNK - 12);
    assert_eq!(near_end, 10);
    assert_eq!(r0.1 - r0.0, 2);

    let straddled = core.reserve_event_ids(&mut r0, 6);
    assert_eq!(straddled, 2 * EVENT_ID_CHUNK);
    assert_eq!(r0, (2 * EVENT_ID_CHUNK + 6, 3 * EVENT_ID_CHUNK));

    let oversize = EVENT_ID_CHUNK + 77;
    let big = core.reserve_event_ids(&mut r1, oversize);
    assert_eq!(big, 3 * EVENT_ID_CHUNK);
    assert_eq!(r1.0, r1.1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eight_ranks_push_and_stream_concurrently_with_unique_event_ids() {
    use std::{collections::HashSet, sync::Barrier};

    const RANKS: usize = 8;
    const PER_RANK: u64 = 250;
    const EVENTS_PER_BATCH: usize = 10;

    let lab = start_rank_lab(RANKS as i32, 512).await;
    let s1 = lab.subscribe(0).expect("sub 1");
    let s2 = lab.subscribe(0).expect("sub 2");

    let barrier = Arc::new(Barrier::new(RANKS + 1));
    let mut producers = Vec::with_capacity(RANKS);
    for r in 0..RANKS {
        let relay = Arc::clone(&lab.relay);
        let barrier = Arc::clone(&barrier);
        producers.push(std::thread::spawn(move || {
            let mut rlg = Relaying {
                config: &relay.config,
                source: &relay.config.sources[r],
                index: r,
                shared: &relay.shared,
                live: &relay.live,
                normalizer: Normalizer::new(),
                progress: &relay.load_source,
                event_ids: (0, 0),
            };
            barrier.wait();
            for seq in 0..PER_RANK {
                let events: Vec<_> = (0..EVENTS_PER_BATCH)
                    .map(|e| {
                        let hash = ((r as i64 + 1) << 24)
                            + (seq as i64 * EVENTS_PER_BATCH as i64)
                            + e as i64;
                        serde_json::json!({
                            "type": "BlockStored",
                            "block_hashes": [hash],
                            "parent_block_hash": null,
                            "token_ids": [0u32, 1u32],
                            "block_size": 2,
                            "lora_id": null,
                            "medium": "GPU",
                        })
                    })
                    .collect();
                let body = rmp_serde::to_vec_named(&serde_json::json!([seq as f64, events, 0]))
                    .expect("encodes");
                rlg.relay_live(seq, super::decode(&body, seq));
            }
        }));
    }
    barrier.wait();

    let drain = |mut stream: BoxStream<common::KvEventBatch>| async move {
        let mut seqs: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
        let mut ids: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
        for _ in 0..(RANKS as u64 * PER_RANK) {
            let batch = read(&mut stream).await;
            let rank = batch.dp_rank.expect("dp_rank");
            seqs.entry(rank).or_default().push(batch.sequence_number);
            for event in &batch.events {
                ids.entry(rank).or_default().push(event.event_id);
            }
        }
        (seqs, ids)
    };
    let ((seqs1, ids1), (seqs2, ids2)) = tokio::join!(drain(s1), drain(s2));
    for p in producers {
        p.join().expect("producer");
    }

    let expected_seqs: Vec<u64> = (0..PER_RANK).collect();
    let expected_events_per_rank = PER_RANK as usize * EVENTS_PER_BATCH;
    for (seqs, ids) in [(seqs1, ids1), (seqs2, ids2)] {
        assert_eq!(seqs.len(), RANKS);
        let mut all_ids = HashSet::with_capacity(RANKS * expected_events_per_rank);
        for r in 0..RANKS as i32 {
            assert_eq!(seqs[&r], expected_seqs, "rank {r} sequences");
            let rank_ids = &ids[&r];
            assert_eq!(rank_ids.len(), expected_events_per_rank);
            assert!(
                rank_ids.windows(2).all(|w| w[0] < w[1]),
                "rank {r} event IDs must increase strictly"
            );
            for &id in rank_ids {
                assert!(all_ids.insert(id), "duplicate event_id {id}");
            }
        }
        assert_eq!(all_ids.len(), RANKS * expected_events_per_rank);
    }
    assert_eq!(
        lab.relay.shared.event_id.0.load(Ordering::Relaxed),
        (RANKS as u64) * 3 * EVENT_ID_CHUNK
    );
    assert_eq!(lab.relay.counts().relayed, RANKS as u64 * PER_RANK);
    assert_eq!(lab.relay.live_ranks(), RANKS);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_eight_rank_push_during_snapshot_cut_and_copy_is_atomic() {
    use std::sync::Barrier;

    const RANKS: usize = 8;
    const PRELOAD: u64 = 40;
    const LIVE: u64 = 60;

    let lab = start_rank_lab(RANKS as i32, 32).await;
    lab.relay.preload(ranked_batches(RANKS as i32, PRELOAD, 4));

    let barrier = Arc::new(Barrier::new(RANKS + 1));
    let mut producers = Vec::with_capacity(RANKS);
    for r in 0..RANKS {
        let relay = Arc::clone(&lab.relay);
        let barrier = Arc::clone(&barrier);
        producers.push(std::thread::spawn(move || {
            let mut rlg = Relaying {
                config: &relay.config,
                source: &relay.config.sources[r],
                index: r,
                shared: &relay.shared,
                live: &relay.live,
                normalizer: Normalizer::new(),
                progress: &relay.load_source,
                event_ids: (0, 0),
            };
            barrier.wait();
            for seq in (PRELOAD + 1)..=(PRELOAD + LIVE) {
                let hash = ((r as i64 + 1) << 24) + seq as i64;
                let body = store_payload(seq as f64, &[hash], None);
                rlg.relay_live(seq, super::decode(&body, seq));
                if seq % 8 == 0 {
                    std::thread::yield_now();
                }
            }
        }));
    }
    barrier.wait();

    let mut stream = lab.subscribe(0).expect("snapshot stream");

    let mut cuts: BTreeMap<i32, u64> = BTreeMap::new();
    let mut last_seen: BTreeMap<i32, u64> = BTreeMap::new();
    loop {
        let batch = read(&mut stream).await;
        let rank = batch.dp_rank.expect("dp_rank");
        if let Some(marker) = batch.snapshot {
            cuts.insert(rank, batch.sequence_number);
            last_seen.insert(rank, batch.sequence_number);
            if marker.index + 1 == marker.count {
                break;
            }
        }
    }
    assert_eq!(cuts.len(), RANKS);

    let remaining: u64 = cuts.values().map(|&cut| (PRELOAD + LIVE) - cut).sum();
    for _ in 0..remaining {
        let batch = read(&mut stream).await;
        let rank = batch.dp_rank.expect("dp_rank");
        let prev = last_seen.get(&rank).copied().expect("rank seen in cut");
        assert_eq!(
            batch.sequence_number,
            prev + 1,
            "rank {rank} gap or duplicate after snapshot cut"
        );
        last_seen.insert(rank, batch.sequence_number);
    }
    for p in producers {
        p.join().expect("producer");
    }
    for r in 0..RANKS as i32 {
        assert_eq!(last_seen[&r], PRELOAD + LIVE);
    }
    assert_eq!(lab.relay.shared.copies_in_flight(), 0);
}

#[test]
fn relay_counts_and_wire_counts_aggregate_global_and_all_ranks() {
    let core = RelayCore::new(3, 16, 1 << 20);
    {
        let mut g = core.global();
        g.counts.served_from_history = 2;
        g.counts.served_snapshots = 3;
        g.counts.snapshots_built = 4;
        g.counts.snapshots_abandoned = 1;
        g.counts.snapshots_failed = 1;
        g.counts.out_of_range = 5;
        g.counts.subscribers_lagged = 6;
    }
    for i in 0..3 {
        let mut r = core.rank(i);
        let n = (i + 1) as u64;
        r.counts.relayed = 10 * n;
        r.counts.undecodable_batches = n;
        r.counts.publisher_gaps = 2 * n;
        r.counts.gap_batches_recovered = 3 * n;
        r.counts.gap_batches_lost = 4 * n;
        r.counts.unknown_before_start = 5 * n;
        r.counts.primed_batches = 6 * n;
        r.counts.publisher_restarts = n;
        r.counts.live_duplicates = 7 * n;
        r.wire.forwarded_stored = 100 * n;
    }

    let expected = RelayCounts {
        relayed: 60,
        undecodable_batches: 6,
        served_from_history: 2,
        served_snapshots: 3,
        snapshots_built: 4,
        snapshots_abandoned: 1,
        snapshots_failed: 1,
        out_of_range: 5,
        publisher_gaps: 12,
        gap_batches_recovered: 18,
        gap_batches_lost: 24,
        unknown_before_start: 30,
        primed_batches: 36,
        publisher_restarts: 6,
        subscribers_lagged: 6,
        live_duplicates: 42,
    };
    assert_eq!(core.counts(), expected);
    assert_eq!(core.lock_all().total_counts(), expected);
    assert_eq!(core.wire_counts().forwarded_stored, 600);
}

#[test]
fn all_ranks_unknown_before_sums_across_ranks_and_inverted_lose_range_is_noop() {
    let core = RelayCore::new(3, 16, 1 << 20);
    assert_eq!(core.lock_all().unknown_before(), 0);
    core.rank(0).unknown_before = 1;
    core.rank(1).unknown_before = 1;
    assert_eq!(core.lock_all().unknown_before(), 2);

    {
        let mut global = core.global();
        let mut record = core.rank(2);
        assert!(!global.lose_range(&mut record, Some(2), 5, 3));
        assert_eq!(record.cursor, None);
        assert_eq!(record.unknown_before, 0);
        assert_eq!(record.counts.gap_batches_lost, 0);
    }
    assert_eq!(core.lock_all().unknown_before(), 2);
}

#[tokio::test(start_paused = true)]
async fn late_load_source_install_rejects_duplicate_and_wakes_open_subscriber() {
    struct CountingLoad {
        running: u32,
        progress: AtomicU64,
    }
    impl LoadSource for CountingLoad {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad {
                running_requests: self.running,
                ..Default::default()
            })
        }
        fn note_engine_progress(&self) {
            self.progress.fetch_add(1, Ordering::Relaxed);
        }
    }

    let start = tokio::time::Instant::now();
    let dir = tempfile::tempdir().expect("tempdir");
    let unbound = format!("ipc://{}", dir.path().join("late-load.ipc").display());
    let mut cfg = RelayConfig::for_publisher(&unbound, None, "kv", 1);
    cfg.load_tick = Duration::from_millis(100);
    cfg.heartbeat_interval = Duration::from_secs(1);
    cfg.heartbeat_backoff = Duration::from_secs(5);
    let relay = KvEventRelay::new(cfg);

    let req = || common::SubscribeKvEventsRequest {
        start_sequence_number: 0,
        load_records_before_first_batch: true,
        loads_only: false,
        content_hashes_only: false,
        publisher_incarnation: 0,
    };
    let mut polled_before = relay.subscribe(req()).expect("subscribe polled_before");
    let mut polled_after = relay.subscribe(req()).expect("subscribe polled_after");
    let mut before_fut = std::pin::pin!(polled_before.next());
    assert!(futures::poll!(before_fut.as_mut()).is_pending());

    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(before_fut.as_mut()).is_pending());

    let first = Arc::new(CountingLoad {
        running: 11,
        progress: AtomicU64::new(0),
    });
    let second = Arc::new(CountingLoad {
        running: 22,
        progress: AtomicU64::new(0),
    });
    assert!(relay
        .load_source
        .set(Arc::clone(&first) as Arc<dyn LoadSource>));
    assert!(!relay
        .load_source
        .set(Arc::clone(&second) as Arc<dyn LoadSource>));
    relay
        .load_source
        .get()
        .expect("installed")
        .note_engine_progress();
    assert_eq!(first.progress.load(Ordering::Relaxed), 1);
    assert_eq!(second.progress.load(Ordering::Relaxed), 0);

    let mut after_fut = std::pin::pin!(polled_after.next());
    assert!(futures::poll!(before_fut.as_mut()).is_pending());
    assert!(futures::poll!(after_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(before_fut.as_mut()).is_pending());
    assert!(futures::poll!(after_fut.as_mut()).is_pending());

    tokio::time::advance(Duration::from_millis(50)).await;
    for (label, fut) in [("polled_before", before_fut), ("polled_after", after_fut)] {
        let batch = timeout(Duration::from_secs(5), fut)
            .await
            .expect(label)
            .expect("stream open")
            .expect("ok batch");
        assert_eq!(start.elapsed(), Duration::from_millis(150));
        let load = batch.load.expect("load record");
        assert!(load.load_only);
        assert_eq!(load.sample, 1);
        assert_eq!(load.running_requests, 11);
    }

    let mut subscribed_after = relay.subscribe(req()).expect("subscribe after install");
    let mut late_sub_fut = std::pin::pin!(subscribed_after.next());
    assert!(futures::poll!(late_sub_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(late_sub_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(50)).await;
    let late_batch = timeout(Duration::from_secs(5), late_sub_fut)
        .await
        .expect("late sub heartbeat")
        .expect("stream open")
        .expect("ok batch");
    assert_eq!(start.elapsed(), Duration::from_millis(250));
    assert_eq!(late_batch.load.expect("late load").running_requests, 11);
}

#[tokio::test(start_paused = true)]
async fn default_load_sample_preserves_unmeasured_placeholder_without_queue_age() {
    struct MixedPlaceholderLoads;
    impl LoadSource for MixedPlaceholderLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            match dp_rank? {
                0 => Some(common::EngineLoad {
                    running_requests: 1,
                    dp_rank_count: Some(3),
                    ..Default::default()
                }),
                1 => Some(common::EngineLoad {
                    running_requests: 0,
                    dp_rank_count: Some(0),
                    ..Default::default()
                }),
                2 => Some(common::EngineLoad {
                    running_requests: 2,
                    dp_rank_count: Some(3),
                    ..Default::default()
                }),
                _ => None,
            }
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let unbound = format!("ipc://{}", dir.path().join("placeholder.ipc").display());
    let mut cfg = RelayConfig::for_publisher(&unbound, None, "kv", 3);
    cfg.load_tick = Duration::from_millis(100);
    cfg.heartbeat_interval = Duration::from_secs(1);
    cfg.heartbeat_backoff = Duration::from_secs(5);
    let relay = KvEventRelay::new(cfg);
    relay.set_load_source(Arc::new(MixedPlaceholderLoads));

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("subscribe");

    tokio::time::advance(Duration::from_millis(100)).await;
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    assert_eq!(record_of(&first).age_ms, 0);

    tokio::time::advance(Duration::from_millis(50)).await;
    let placeholder = read(&mut stream).await;
    assert_eq!(placeholder.dp_rank, Some(1));
    assert_eq!(record_of(&placeholder).dp_rank_count, Some(0));
    assert_eq!(record_of(&placeholder).age_ms, 0);

    let measured = read(&mut stream).await;
    assert_eq!(measured.dp_rank, Some(2));
    assert_eq!(record_of(&measured).dp_rank_count, Some(3));
    assert_eq!(record_of(&measured).age_ms, 50);
}

#[tokio::test]
async fn publisher_incarnation_gates_resume_and_resyncs_restarted_relay_past_old_cursor() {
    let batch2 = golden::bytes(golden::BATCH2);

    let mut life1 = start_lab(10, false).await;
    let inc1 = life1.relay.incarnation();
    assert_ne!(inc1, 0, "relay incarnation must be non-zero");
    life1.prime().await;
    for seq in 1..=3 {
        life1.publish(seq, &batch2).await;
    }
    wait_relayed(&life1.relay, 4).await;

    let mut initial = life1.subscribe(0).expect("initial subscribe");
    for expected in 0..=3 {
        let batch = read(&mut initial).await;
        assert_eq!(batch.sequence_number, expected);
        assert_eq!(batch.publisher_incarnation, inc1);
    }

    // Reconnect with matching (incarnation, cursor) resumes incrementally without clearing.
    let mut resumed = life1
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 2,
            publisher_incarnation: inc1,
            ..Default::default()
        })
        .expect("matching incarnation resumes incrementally");
    let replayed = read(&mut resumed).await;
    assert_eq!(replayed.sequence_number, 3);
    assert_eq!(replayed.publisher_incarnation, inc1);
    assert!(replayed.snapshot.is_none());
    assert_eq!(life1.relay.counts().out_of_range, 0);

    // Restart a new relay in place whose new life already outpaced old cursor 3.
    let mut life2 = start_lab(3, false).await;
    let inc2 = life2.relay.incarnation();
    assert_ne!(inc2, 0);
    assert_ne!(
        inc2, inc1,
        "restarted relay must choose a fresh incarnation"
    );
    life2.prime().await;
    for seq in 1..=8 {
        life2.publish(seq, &batch2).await;
    }
    wait_relayed(&life2.relay, 9).await;

    // Resuming with old incarnation is rejected even though cursor 6 sits inside life2's window.
    let mismatch = refused(life2.relay.subscribe(common::SubscribeKvEventsRequest {
        start_sequence_number: 6,
        publisher_incarnation: inc1,
        ..Default::default()
    }));
    assert_eq!(mismatch.code(), tonic::Code::OutOfRange);
    assert!(mismatch.message().contains("publisher incarnation"));
    assert_eq!(life2.relay.counts().out_of_range, 1);

    // Even cursor 0 with a stale incarnation (seq 0 already applied) is rejected.
    let mismatch_zero = refused(life2.relay.subscribe(common::SubscribeKvEventsRequest {
        start_sequence_number: 0,
        publisher_incarnation: inc1,
        ..Default::default()
    }));
    assert_eq!(mismatch_zero.code(), tonic::Code::OutOfRange);

    // Resubscribing from (0, 0) serves a full snapshot under the new incarnation.
    let mut snap = life2.subscribe(0).expect("snapshot after resync");
    let chunk = read(&mut snap).await;
    assert!(chunk.snapshot.is_some());
    assert_eq!(chunk.sequence_number, 8);
    assert_eq!(chunk.publisher_incarnation, inc2);

    // Legacy client (publisher_incarnation == 0) keeps existing cursor semantics.
    let mut legacy = life2
        .subscribe(6)
        .expect("legacy cursor inside window resumes");
    for expected in 7..=8 {
        let batch = read(&mut legacy).await;
        assert_eq!(batch.sequence_number, expected);
        assert_eq!(batch.publisher_incarnation, inc2);
    }

    // In-process publisher restart rotates incarnation too.
    let before_restart = life2.relay.incarnation();
    life2.publish(0, &golden::bytes(golden::BATCH1)).await;
    for seq in 1..=8 {
        life2.publish(seq, &batch2).await;
    }
    wait_relayed(&life2.relay, 18).await;
    let after_restart = life2.relay.incarnation();
    assert_ne!(after_restart, 0);
    assert_ne!(after_restart, before_restart);
    let stale_after_in_process = refused(life2.relay.subscribe(common::SubscribeKvEventsRequest {
        start_sequence_number: 6,
        publisher_incarnation: before_restart,
        ..Default::default()
    }));
    assert_eq!(stale_after_in_process.code(), tonic::Code::OutOfRange);
}

type FrameResult = Result<FrameMessage, String>;
type FrameRx = mpsc::UnboundedReceiver<FrameResult>;
type FrameTx = mpsc::UnboundedSender<FrameResult>;

struct MpscSubStream {
    rx: FrameRx,
}

impl SubFrameStream for MpscSubStream {
    fn recv(&mut self) -> BoxFuture<'_, FrameResult> {
        Box::pin(async move {
            match self.rx.recv().await {
                Some(item) => item,
                None => std::future::pending().await,
            }
        })
    }
}

struct MpscReplayStream {
    rx: FrameRx,
}

impl ReplayFrameStream for MpscReplayStream {
    fn recv(&mut self) -> BoxFuture<'_, FrameResult> {
        Box::pin(async move {
            match self.rx.recv().await {
                Some(item) => item,
                None => std::future::pending().await,
            }
        })
    }
}

enum ReplayPlan {
    Frames(Vec<FrameResult>),
    Fail(String),
    Hang,
}

#[derive(Default)]
struct MpscZmqState {
    subs: BTreeMap<String, VecDeque<Result<FrameRx, Status>>>,
    replays: BTreeMap<String, VecDeque<ReplayPlan>>,
    subscribed: Vec<(String, String)>,
    replay_calls: Vec<(String, u64)>,
}

#[derive(Default)]
struct MpscZmqTransport {
    state: Mutex<MpscZmqState>,
}

impl MpscZmqTransport {
    fn add_live_channel(&self, endpoint: &str) -> FrameTx {
        let (tx, rx) = mpsc::unbounded_channel();
        self.state
            .lock()
            .expect("lock")
            .subs
            .entry(endpoint.to_string())
            .or_default()
            .push_back(Ok(rx));
        tx
    }

    fn add_live_error(&self, endpoint: &str, status: Status) {
        self.state
            .lock()
            .expect("lock")
            .subs
            .entry(endpoint.to_string())
            .or_default()
            .push_back(Err(status));
    }

    fn push_replay(&self, endpoint: &str, plan: ReplayPlan) {
        self.state
            .lock()
            .expect("lock")
            .replays
            .entry(endpoint.to_string())
            .or_default()
            .push_back(plan);
    }

    fn subscriptions(&self) -> Vec<(String, String)> {
        self.state.lock().expect("lock").subscribed.clone()
    }

    fn replay_calls(&self) -> Vec<(String, u64)> {
        self.state.lock().expect("lock").replay_calls.clone()
    }
}

impl ZmqFrameTransport for MpscZmqTransport {
    fn subscribe(
        &self,
        endpoint: &str,
        topic: &str,
    ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>> {
        let result = {
            let mut state = self.state.lock().expect("lock");
            state
                .subscribed
                .push((endpoint.to_string(), topic.to_string()));
            state
                .subs
                .get_mut(endpoint)
                .and_then(VecDeque::pop_front)
                .unwrap_or_else(|| {
                    Err(Status::failed_precondition(format!(
                        "no sub configured for {endpoint}"
                    )))
                })
        };
        Box::pin(async move {
            result.map(|rx| Box::new(MpscSubStream { rx }) as Box<dyn SubFrameStream>)
        })
    }

    fn open_replay(
        &self,
        endpoint: &str,
        from: u64,
    ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        let plan = {
            let mut state = self.state.lock().expect("lock");
            state.replay_calls.push((endpoint.to_string(), from));
            state
                .replays
                .get_mut(endpoint)
                .and_then(VecDeque::pop_front)
                .unwrap_or_else(|| {
                    ReplayPlan::Fail(format!("no replay configured for {endpoint} from {from}"))
                })
        };
        match plan {
            ReplayPlan::Frames(frames) => {
                let (tx, rx) = mpsc::unbounded_channel();
                for frame in frames {
                    let _ = tx.send(frame);
                }
                Box::pin(async move {
                    Ok(Box::new(MpscReplayStream { rx }) as Box<dyn ReplayFrameStream>)
                })
            }
            ReplayPlan::Fail(error) => Box::pin(async move { Err(error) }),
            ReplayPlan::Hang => Box::pin(std::future::pending()),
        }
    }
}

fn live_frame(topic: &[u8], seq: u64, payload: &[u8]) -> FrameMessage {
    vec![
        bytes::Bytes::copy_from_slice(topic),
        bytes::Bytes::copy_from_slice(&seq.to_be_bytes()),
        bytes::Bytes::copy_from_slice(payload),
    ]
}

fn vllm_replay_frame(seq: u64, payload: &[u8]) -> FrameMessage {
    vec![
        bytes::Bytes::new(),
        bytes::Bytes::new(),
        bytes::Bytes::copy_from_slice(&seq.to_be_bytes()),
        bytes::Bytes::copy_from_slice(payload),
    ]
}

fn sglang_replay_frame(seq: u64, payload: &[u8]) -> FrameMessage {
    vec![
        bytes::Bytes::new(),
        bytes::Bytes::copy_from_slice(&seq.to_be_bytes()),
        bytes::Bytes::copy_from_slice(payload),
    ]
}

fn vllm_end_marker() -> FrameMessage {
    vec![
        bytes::Bytes::new(),
        bytes::Bytes::new(),
        bytes::Bytes::copy_from_slice(&END_SEQUENCE),
        bytes::Bytes::new(),
    ]
}

fn sglang_end_marker() -> FrameMessage {
    vec![
        bytes::Bytes::new(),
        bytes::Bytes::copy_from_slice(&END_SEQUENCE),
        bytes::Bytes::new(),
    ]
}

async fn yield_settled() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

async fn yield_until(label: &str, mut cond: impl FnMut() -> bool) {
    for _ in 0..1_000 {
        if cond() {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("condition never settled: {label}");
}

#[tokio::test(start_paused = true)]
async fn in_process_transport_relays_live_multi_rank_frames_and_heartbeats_under_paused_clock() {
    struct MultiRankLoads {
        progress: AtomicU64,
    }
    impl LoadSource for MultiRankLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let running = match dp_rank? {
                0 => 9,
                1 => 11,
                _ => return None,
            };
            Some(common::EngineLoad {
                running_requests: running,
                dp_rank_count: Some(2),
                ..Default::default()
            })
        }

        fn note_engine_progress(&self) {
            self.progress.fetch_add(1, Ordering::Relaxed);
        }
    }

    let start = tokio::time::Instant::now();
    let transport = Arc::new(MpscZmqTransport::default());
    let tx0 = transport.add_live_channel("inproc://live-r0");
    let tx1 = transport.add_live_channel("inproc://live-r1");
    let mut cfg = RelayConfig::from_sources(
        vec![
            RankSource {
                rank: 0,
                endpoint: "inproc://live-r0".into(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "inproc://live-r1".into(),
                replay_endpoint: None,
                topic: Some("kv.r1".into()),
            },
        ],
        "kv",
    );
    cfg.load_tick = DEFAULT_LOAD_TICK;
    cfg.heartbeat_interval = DEFAULT_HEARTBEAT_INTERVAL;
    cfg.heartbeat_backoff = DEFAULT_HEARTBEAT_BACKOFF;

    let loads = Arc::new(MultiRankLoads {
        progress: AtomicU64::new(0),
    });
    let relay = KvEventRelay::with_transport(
        cfg,
        None,
        Arc::clone(&transport) as Arc<dyn ZmqFrameTransport>,
    );
    assert!(relay
        .load_source
        .set(Arc::clone(&loads) as Arc<dyn LoadSource>));
    relay.start();
    yield_until("subscribed", || relay.subscribed()).await;
    assert_eq!(start.elapsed(), Duration::ZERO);

    let mut subs = transport.subscriptions();
    subs.sort();
    assert_eq!(
        subs,
        vec![
            ("inproc://live-r0".to_string(), "kv".to_string()),
            ("inproc://live-r1".to_string(), "kv.r1".to_string()),
        ]
    );

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("subscribe");

    let payload = golden::bytes(golden::BATCH2);
    tx0.send(Ok(vec![
        bytes::Bytes::from_static(b"kv"),
        bytes::Bytes::copy_from_slice(&0u64.to_be_bytes()),
    ]))
    .expect("short frame");
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(relay.counts().relayed, 0);
    assert_eq!(relay.counts().undecodable_batches, 0);

    tx0.send(Ok(live_frame(b"kv", 0, &payload))).expect("r0");
    tx1.send(Ok(live_frame(b"kv.r1", 0, &payload))).expect("r1");
    yield_until("both live ranks relayed", || relay.counts().relayed == 2).await;
    assert_eq!(loads.progress.load(Ordering::Relaxed), 2);

    let mut live_ranks = BTreeSet::new();
    for _ in 0..2 {
        let batch = read(&mut stream).await;
        assert_eq!(batch.sequence_number, 0);
        assert!(!record_of(&batch).load_only);
        live_ranks.insert(batch.dp_rank);
    }
    assert_eq!(live_ranks, BTreeSet::from([Some(0), Some(1)]));
    assert_eq!(start.elapsed(), Duration::ZERO);

    tokio::time::advance(DEFAULT_HEARTBEAT_INTERVAL).await;
    let mut hb_loads = BTreeMap::new();
    for _ in 0..2 {
        let hb = read(&mut stream).await;
        let load = record_of(&hb);
        assert!(load.load_only);
        hb_loads.insert(hb.dp_rank, load.running_requests);
    }
    assert_eq!(hb_loads, BTreeMap::from([(Some(0), 9), (Some(1), 11)]));
    assert_eq!(start.elapsed(), DEFAULT_HEARTBEAT_INTERVAL);
}

#[tokio::test(start_paused = true)]
async fn in_process_transport_recovers_gaps_and_multi_page_replay_under_paused_clock() {
    let p0 = golden::bytes(golden::BATCH1);
    let p1 = golden::bytes(golden::BATCH2);
    let p2 = wire_batch_payload(2.0, serde_json::json!([]));
    let p3 = wire_batch_payload(3.0, serde_json::json!([]));
    let p4 = wire_batch_payload(4.0, serde_json::json!([]));
    let p5 = wire_batch_payload(5.0, serde_json::json!([]));
    let p6 = wire_batch_payload(6.0, serde_json::json!([]));

    let transport = Arc::new(MpscZmqTransport::default());
    let live_tx = transport.add_live_channel("inproc://gap-live");
    transport.push_replay(
        "inproc://gap-replay",
        ReplayPlan::Frames(vec![
            Ok(vllm_replay_frame(0, &p0)),
            Ok(vllm_replay_frame(1, &p1)),
        ]),
    );
    transport.push_replay(
        "inproc://gap-replay",
        ReplayPlan::Frames(vec![
            Ok(sglang_replay_frame(1, &p1)),
            Ok(sglang_replay_frame(2, &p2)),
            Ok(sglang_end_marker()),
        ]),
    );
    transport.push_replay(
        "inproc://gap-replay",
        ReplayPlan::Frames(vec![
            Ok(vllm_replay_frame(3, &p3)),
            Ok(vllm_replay_frame(5, &p5)),
        ]),
    );
    transport.push_replay(
        "inproc://gap-replay",
        ReplayPlan::Frames(vec![
            Ok(vllm_replay_frame(4, &p4)),
            Ok(vllm_replay_frame(5, &p5)),
        ]),
    );

    let mut cfg = RelayConfig::from_sources(
        vec![RankSource {
            rank: 0,
            endpoint: "inproc://gap-live".into(),
            replay_endpoint: Some("inproc://gap-replay".into()),
            topic: None,
        }],
        "kv",
    );
    cfg.replay_timeout = Duration::from_secs(5);
    cfg.replay_idle = DEFAULT_REPLAY_IDLE;

    let relay = KvEventRelay::with_transport(
        cfg,
        None,
        Arc::clone(&transport) as Arc<dyn ZmqFrameTransport>,
    );
    relay.start();
    yield_until("page 1 open", || transport.replay_calls().len() == 1).await;
    yield_settled().await;
    tokio::time::advance(DEFAULT_REPLAY_IDLE).await;
    yield_until("start replay primed", || relay.counts().primed_batches == 3).await;
    assert_eq!(relay.counts().relayed, 3);
    assert_eq!(
        transport.replay_calls(),
        vec![
            ("inproc://gap-replay".to_string(), 0),
            ("inproc://gap-replay".to_string(), 1),
        ]
    );

    live_tx.send(Ok(live_frame(b"kv", 6, &p6))).expect("seq 6");
    yield_until("gap recovered", || relay.counts().relayed == 7).await;
    let counts = relay.counts();
    assert_eq!(counts.publisher_gaps, 1);
    assert_eq!(counts.gap_batches_recovered, 3);
    assert_eq!(counts.gap_batches_lost, 0);
    assert_eq!(
        transport.replay_calls(),
        vec![
            ("inproc://gap-replay".to_string(), 0),
            ("inproc://gap-replay".to_string(), 1),
            ("inproc://gap-replay".to_string(), 3),
            ("inproc://gap-replay".to_string(), 4),
        ]
    );

    let restart_transport = Arc::new(MpscZmqTransport::default());
    let _restart_live = restart_transport.add_live_channel("inproc://restart-live");
    restart_transport.push_replay(
        "inproc://restart-replay",
        ReplayPlan::Frames(vec![
            Ok(vllm_replay_frame(0, &p0)),
            Ok(vllm_replay_frame(1, &p1)),
        ]),
    );
    restart_transport.push_replay(
        "inproc://restart-replay",
        ReplayPlan::Frames(vec![Ok(vllm_replay_frame(1, &p2)), Ok(vllm_end_marker())]),
    );
    restart_transport.push_replay(
        "inproc://restart-replay",
        ReplayPlan::Frames(vec![Ok(vllm_replay_frame(0, &p2)), Ok(vllm_end_marker())]),
    );
    let mut restart_cfg = RelayConfig::from_sources(
        vec![RankSource {
            rank: 0,
            endpoint: "inproc://restart-live".into(),
            replay_endpoint: Some("inproc://restart-replay".into()),
            topic: None,
        }],
        "kv",
    );
    restart_cfg.replay_idle = DEFAULT_REPLAY_IDLE;
    let restart_relay = KvEventRelay::with_transport(
        restart_cfg,
        None,
        Arc::clone(&restart_transport) as Arc<dyn ZmqFrameTransport>,
    );
    restart_relay.start();
    yield_until("restart page 1", || {
        restart_transport.replay_calls().len() == 1
    })
    .await;
    yield_settled().await;
    tokio::time::advance(DEFAULT_REPLAY_IDLE).await;
    yield_until("restart observed", || {
        restart_relay.counts().publisher_restarts == 1
    })
    .await;
    yield_settled().await;
    tokio::time::advance(PRIME_RETRY).await;
    yield_until("re-primed after restart", || {
        restart_relay.counts().primed_batches == 1
    })
    .await;
    assert_eq!(
        restart_transport.replay_calls(),
        vec![
            ("inproc://restart-replay".to_string(), 0),
            ("inproc://restart-replay".to_string(), 1),
            ("inproc://restart-replay".to_string(), 0),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn in_process_transport_handles_subscribe_error_recv_retry_and_replay_failures() {
    let sub_err_transport = Arc::new(MpscZmqTransport::default());
    sub_err_transport.add_live_error(
        "inproc://bad-sub",
        Status::failed_precondition("inproc sub boom"),
    );
    let bad_cfg = RelayConfig::from_sources(
        vec![RankSource {
            rank: 0,
            endpoint: "inproc://bad-sub".into(),
            replay_endpoint: None,
            topic: None,
        }],
        "kv",
    );
    let bad_relay = KvEventRelay::with_transport(
        bad_cfg,
        None,
        Arc::clone(&sub_err_transport) as Arc<dyn ZmqFrameTransport>,
    );
    let mut bad_stream = bad_relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .expect("initial subscribe");
    let status = read_error(&mut bad_stream).await;
    assert!(status.message().contains("inproc://bad-sub"), "{status}");
    assert!(status.message().contains("inproc sub boom"), "{status}");
    assert!(bad_relay.subscribed());
    let late_err = bad_relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 0,
        })
        .err()
        .expect("late subscribe fails");
    assert!(
        late_err.message().contains("inproc://bad-sub"),
        "{late_err}"
    );
    assert!(late_err.message().contains("inproc sub boom"), "{late_err}");

    let p0 = golden::bytes(golden::BATCH1);
    let retry_transport = Arc::new(MpscZmqTransport::default());
    let retry_tx = retry_transport.add_live_channel("inproc://retry-live");
    let retry_cfg = RelayConfig::from_sources(
        vec![RankSource {
            rank: 0,
            endpoint: "inproc://retry-live".into(),
            replay_endpoint: None,
            topic: None,
        }],
        "kv",
    );
    let retry_relay = KvEventRelay::with_transport(
        retry_cfg,
        None,
        Arc::clone(&retry_transport) as Arc<dyn ZmqFrameTransport>,
    );
    retry_relay.start();
    yield_until("retry subscribed", || retry_relay.subscribed()).await;
    retry_tx
        .send(Err("transient sub error".into()))
        .expect("send err");
    retry_tx
        .send(Ok(live_frame(b"kv", 0, &p0)))
        .expect("send seq 0");
    yield_settled().await;
    assert_eq!(retry_relay.counts().relayed, 0);
    tokio::time::advance(Duration::from_millis(99)).await;
    yield_settled().await;
    assert_eq!(retry_relay.counts().relayed, 0);
    tokio::time::advance(Duration::from_millis(1)).await;
    yield_until("relayed after 100ms retry", || {
        retry_relay.counts().relayed == 1
    })
    .await;

    let replay_fail_transport = Arc::new(MpscZmqTransport::default());
    let _fail_live = replay_fail_transport.add_live_channel("inproc://rfail-live");
    replay_fail_transport.push_replay("inproc://rfail-replay", ReplayPlan::Hang);
    replay_fail_transport.push_replay(
        "inproc://rfail-replay",
        ReplayPlan::Fail("open failed".into()),
    );
    replay_fail_transport.push_replay(
        "inproc://rfail-replay",
        ReplayPlan::Frames(vec![Ok(vllm_replay_frame(0, &p0))]),
    );
    replay_fail_transport.push_replay(
        "inproc://rfail-replay",
        ReplayPlan::Fail("page2 failed".into()),
    );
    let mut replay_fail_cfg = RelayConfig::from_sources(
        vec![RankSource {
            rank: 0,
            endpoint: "inproc://rfail-live".into(),
            replay_endpoint: Some("inproc://rfail-replay".into()),
            topic: None,
        }],
        "kv",
    );
    replay_fail_cfg.replay_timeout = Duration::from_secs(2);
    replay_fail_cfg.replay_idle = DEFAULT_REPLAY_IDLE;
    let replay_fail_relay = KvEventRelay::with_transport(
        replay_fail_cfg,
        None,
        Arc::clone(&replay_fail_transport) as Arc<dyn ZmqFrameTransport>,
    );
    replay_fail_relay.start();
    yield_until("first hang open", || {
        replay_fail_transport.replay_calls().len() == 1
    })
    .await;
    yield_settled().await;
    tokio::time::advance(Duration::from_secs(2)).await;
    yield_settled().await;
    assert_eq!(replay_fail_transport.replay_calls().len(), 1);
    tokio::time::advance(PRIME_RETRY).await;
    yield_until("second error open", || {
        replay_fail_transport.replay_calls().len() == 2
    })
    .await;
    yield_settled().await;
    assert_eq!(replay_fail_relay.counts().primed_batches, 0);
    tokio::time::advance(PRIME_RETRY).await;
    yield_until("third page opens", || {
        replay_fail_transport.replay_calls().len() == 3
    })
    .await;
    yield_settled().await;
    tokio::time::advance(DEFAULT_REPLAY_IDLE).await;
    yield_until("page 2 fails cleanly preserving page 1", || {
        replay_fail_relay.counts().primed_batches == 1
            && replay_fail_transport.replay_calls().len() == 4
    })
    .await;
    assert_eq!(replay_fail_relay.counts().relayed, 1);

    let malformed_transport = Arc::new(MpscZmqTransport::default());
    let dyn_transport: Arc<dyn ZmqFrameTransport> =
        Arc::clone(&malformed_transport) as Arc<dyn ZmqFrameTransport>;
    let cases = [
        (
            ReplayPlan::Frames(vec![Ok(vec![bytes::Bytes::new(), bytes::Bytes::new()])]),
            "2 frames",
        ),
        (
            ReplayPlan::Frames(vec![Ok(vec![bytes::Bytes::new(); 5])]),
            "5 frames",
        ),
        (
            ReplayPlan::Frames(vec![Ok(vec![
                bytes::Bytes::new(),
                bytes::Bytes::from_static(&[1, 2, 3]),
                bytes::Bytes::new(),
            ])]),
            "malformed replay sequence",
        ),
        (
            ReplayPlan::Frames(vec![Err("recv boom".into())]),
            "recv boom",
        ),
    ];
    for (plan, expected) in cases {
        malformed_transport.push_replay("inproc://malformed", plan);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let err = TASK_TRANSPORT
            .scope(
                Arc::clone(&dyn_transport),
                replay_page(
                    "inproc://malformed",
                    0,
                    None,
                    deadline,
                    Duration::from_secs(1),
                    DEFAULT_REPLAY_IDLE,
                ),
            )
            .await
            .expect_err(expected);
        assert!(err.contains(expected), "expected {expected} in {err}");
    }

    malformed_transport.push_replay("inproc://short-deadline", ReplayPlan::Hang);
    let start = tokio::time::Instant::now();
    let short_deadline = start + Duration::from_millis(500);
    let timeout_err = TASK_TRANSPORT
        .scope(
            Arc::clone(&dyn_transport),
            replay_page(
                "inproc://short-deadline",
                0,
                None,
                short_deadline,
                Duration::from_secs(5),
                DEFAULT_REPLAY_IDLE,
            ),
        )
        .await
        .expect_err("bounded by deadline");
    assert!(timeout_err.contains("in time"), "{timeout_err}");
    assert_eq!(start.elapsed(), Duration::from_millis(500));
}

#[tokio::test(start_paused = true)]
async fn in_process_transport_with_small_live_capacity_triggers_lag_refill() {
    let payload = golden::bytes(golden::BATCH2);
    let run_burst = |capacity: Option<usize>| {
        let payload = payload.clone();
        async move {
            let transport = Arc::new(MpscZmqTransport::default());
            let tx = transport.add_live_channel("inproc://lag-live");
            let mut cfg = RelayConfig::from_sources(
                vec![RankSource {
                    rank: 0,
                    endpoint: "inproc://lag-live".into(),
                    replay_endpoint: None,
                    topic: None,
                }],
                "kv",
            );
            cfg.history_batches = 64;
            cfg.history_bytes = 1024 * 1024;
            let relay = KvEventRelay::with_transport(
                cfg,
                capacity,
                Arc::clone(&transport) as Arc<dyn ZmqFrameTransport>,
            );
            relay.start();
            yield_until("lag relay subscribed", || relay.subscribed()).await;

            let mut stream = relay
                .subscribe(common::SubscribeKvEventsRequest {
                    start_sequence_number: 0,
                    load_records_before_first_batch: false,
                    loads_only: false,
                    content_hashes_only: false,
                    publisher_incarnation: 0,
                })
                .expect("subscribe");
            tx.send(Ok(live_frame(b"kv", 0, &payload))).expect("seq 0");
            let first = read(&mut stream).await;
            assert_eq!(first.sequence_number, 0);

            for seq in 1..=8u64 {
                tx.send(Ok(live_frame(b"kv", seq, &payload)))
                    .expect("burst");
            }
            yield_until("burst relayed", || relay.counts().relayed == 9).await;

            let mut seqs = Vec::with_capacity(8);
            for _ in 0..8 {
                seqs.push(read(&mut stream).await.sequence_number);
            }
            assert_eq!(seqs, (1..=8).collect::<Vec<_>>());
            relay.counts().subscribers_lagged
        }
    };

    assert!(run_burst(Some(2)).await >= 1);
    assert_eq!(run_burst(None).await, 0);
}

async fn read_wire(
    stream: &mut BoxStream<WireKvEventBatch>,
    skipped_loads: Option<&mut u64>,
) -> WireKvEventBatch {
    use prost::Message;

    let mut skipped_loads = skipped_loads;
    timeout(Duration::from_secs(5), async {
        loop {
            let item = stream
                .next()
                .await
                .expect("wire stream open")
                .expect("wire batch ok");
            if let WireKvEventBatch::Batch(ref batch) = item {
                if load_only_marker(batch) {
                    if let Some(counter) = skipped_loads.as_deref_mut() {
                        *counter += 1;
                    }
                    let encoded = encode_wire(item);
                    let decoded =
                        common::KvEventBatch::decode(encoded.as_slice()).expect("decodes");
                    assert_eq!(encoded, decoded.encode_to_vec());
                    continue;
                }
            }
            return item;
        }
    })
    .await
    .expect("wire batch in time")
}

fn encode_wire(item: WireKvEventBatch) -> Vec<u8> {
    let mut buf = bytes::BytesMut::new();
    let mut reserved = None;
    crate::servicer::write_wire_batch(item, &mut buf, |buf, len| {
        reserved = Some(len);
        buf.reserve(len);
    });
    assert_eq!(
        reserved,
        Some(buf.len()),
        "write_wire_batch must reserve the exact encoded length"
    );
    buf.to_vec()
}

#[test]
fn wire_codec_matches_prost_encoding_byte_for_byte() {
    use prost::Message;

    let rich_load = common::EngineLoad {
        running_requests: 5,
        waiting_requests: 2,
        waiting_uncached_tokens: Some(128),
        token_usage: 0.42,
        active_token_usage: Some(0.31),
        gen_throughput: 912.5,
        max_running_requests: 256,
        age_ms: 4,
        sample: 77,
        load_only: false,
        cache_hit_rate: Some(0.8),
        num_used_tokens: Some(4096),
        max_total_num_tokens: Some(65536),
        engine_silence_ms: Some(12),
        engine_reports_steps: Some(true),
        prefill_pending_tokens: Some(64),
        prefill_throughput: Some(2048.0),
        num_resident_tokens: Some(8192),
        values: vec![common::NamedValue {
            name: "kv_used".to_string(),
            unit: "tokens".to_string(),
            value: 4096.0,
            age_ms: Some(1),
        }],
        dp_rank_count: Some(2),
        estimated_running_prefill_tokens: Some(32.0),
        estimated_prefill_token_rate: Some(512.0),
        ..Default::default()
    };

    let with_blocks = common::KvEventBatch {
        sequence_number: 42,
        timestamp: 1_700_000_123.5,
        events: vec![
            common::KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Cleared(common::KvCacheCleared {
                    ownership: Some("engine".to_string()),
                })),
            },
            common::KvCacheEvent {
                event_id: 2,
                data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                    blocks: vec![common::KvBlock {
                        block_hash: 99,
                        token_ids: vec![1, 2, 3, 4, 16384, 2_097_152],
                        block_size: 6,
                        lora_id: Some(7),
                        cache_level: Some(0),
                        extra_keys: vec![common::KvBlockExtraKey {
                            key: Some(common::kv_block_extra_key::Key::Text("salt-a".to_string())),
                        }],
                    }],
                    parent_block_hash: Some(98),
                    tier: Some(KvCacheTier::Device as i32),
                    medium: Some("GPU".to_string()),
                    group_idx: Some(0),
                    kv_cache_spec_kind: Some("full_attention".to_string()),
                    locality: Some(KvCacheLocality::Local as i32),
                    ownership: Some("engine".to_string()),
                    ..Default::default()
                })),
            },
            common::KvCacheEvent {
                event_id: 3,
                data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                    block_hashes: vec![98],
                    tier: Some(KvCacheTier::Device as i32),
                    medium: Some("GPU".to_string()),
                    ..Default::default()
                })),
            },
        ],
        dp_rank: Some(1),
        snapshot: Some(common::KvSnapshotChunk {
            index: 0,
            count: 2,
            blocks: 1,
            unknown_before: 0,
        }),
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    };

    let without_blocks = common::KvEventBatch {
        sequence_number: 7,
        timestamp: 1_700_000_001.25,
        events: vec![common::KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Cleared(common::KvCacheCleared {
                ownership: Some("engine".to_string()),
            })),
        }],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    };

    let loads = [None, Some(common::EngineLoad::default()), Some(rich_load)];
    for base in [&with_blocks, &without_blocks] {
        // Test both clean inputs and inputs that already carried tail fields 8..=10.
        let seeded_with_tail = common::KvEventBatch {
            load: loads[2].clone(),
            publisher_incarnation: 999,
            replayed: true,
            ..base.clone()
        };
        for encoded_source in [base, &seeded_with_tail] {
            for load in &loads {
                for incarnation in [0u64, 1, 77, u64::MAX] {
                    for replayed in [false, true] {
                        let expected_batch = common::KvEventBatch {
                            load: load.clone(),
                            publisher_incarnation: incarnation,
                            replayed,
                            ..base.clone()
                        };
                        let expected_bytes = expected_batch.encode_to_vec();
                        let wire_bytes = encode_wire(WireKvEventBatch::PreEncoded {
                            prefix: EncodedBatch::new(encoded_source).wire_bytes(),
                            load: load.clone(),
                            publisher_incarnation: incarnation,
                            replayed,
                        });
                        assert_eq!(wire_bytes, expected_bytes);
                        assert_eq!(
                            common::KvEventBatch::decode(wire_bytes.as_slice()).expect("decodes"),
                            expected_batch
                        );
                        let full_bytes = encode_wire(WireKvEventBatch::Batch(expected_batch));
                        assert_eq!(full_bytes, expected_bytes);
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn wire_stream_shares_one_buffer_and_releases_when_last_subscriber_drops() {
    let loads = StubLoads::new(3, 1);
    LIVE_CHANNEL_FOR_TEST.with(|cap| cap.set(2));
    let mut lab = start_lab_with_loads_at(
        Arc::clone(&loads),
        Duration::from_secs(60),
        Duration::from_secs(60),
        Duration::from_secs(60),
        false,
    )
    .await;
    LIVE_CHANNEL_FOR_TEST.with(|cap| cap.set(LIVE_CHANNEL));
    {
        let mut rank = lab.relay.shared.rank(0);
        rank.history = History::new(2, usize::MAX);
    }
    lab.prime().await;
    lab.publish(1, &store_payload(2.0, &[10, 11], None)).await;
    wait_relayed(&lab.relay, 2).await;

    let mut streams: Vec<_> = (0..4)
        .map(|_| {
            lab.relay
                .subscribe_wire(common::SubscribeKvEventsRequest::default())
                .expect("subscribed")
        })
        .collect();

    let mut seq0_held = Vec::new();
    for expected_seq in 0..=1u64 {
        let mut ptr_and_len = None;
        for (sub_idx, stream) in streams.iter_mut().enumerate() {
            let WireKvEventBatch::PreEncoded {
                prefix: bytes,
                publisher_incarnation,
                replayed,
                ..
            } = read_wire(stream, None).await
            else {
                panic!("expected pre-encoded history batch");
            };
            let current = (bytes.as_ptr(), bytes.len());
            if let Some(first) = ptr_and_len {
                assert_eq!(
                    current, first,
                    "subscriber {sub_idx} must share the exact history buffer for seq {expected_seq}"
                );
            } else {
                ptr_and_len = Some(current);
            }
            assert_ne!(publisher_incarnation, 0);
            assert!(replayed, "history catch-up batch at join must set replayed");
            let decoded = EncodedBatch::decode_bytes(&bytes).expect("decodes");
            assert_eq!(decoded.sequence_number, expected_seq);
            assert_eq!(decoded.load, None);
            if expected_seq == 0 {
                seq0_held.push(bytes);
            }
        }
    }

    // Publish 4 more batches so seq 0 is evicted from both history (cap 2) and live channel (cap 2).
    for expected_seq in 2..=5u64 {
        loads.set(expected_seq as u32, 0);
        lab.publish(
            expected_seq,
            &store_payload(
                expected_seq as f64 + 1.0,
                &[100 + expected_seq as i64],
                None,
            ),
        )
        .await;
        let mut ptr_and_len = None;
        for (sub_idx, stream) in streams.iter_mut().enumerate() {
            let WireKvEventBatch::PreEncoded {
                prefix: bytes,
                publisher_incarnation,
                replayed,
                ..
            } = read_wire(stream, None).await
            else {
                panic!("expected pre-encoded live batch");
            };
            let current = (bytes.as_ptr(), bytes.len());
            if let Some(first) = ptr_and_len {
                assert_eq!(
                    current, first,
                    "subscriber {sub_idx} must share the exact live buffer for seq {expected_seq}"
                );
            } else {
                ptr_and_len = Some(current);
            }
            assert_ne!(publisher_incarnation, 0);
            assert!(!replayed);
            let decoded = EncodedBatch::decode_bytes(&bytes).expect("decodes");
            assert_eq!(decoded.sequence_number, expected_seq);
            assert_eq!(
                stored_hashes(&decoded),
                vec![(None, vec![100 + expected_seq as i64])]
            );
        }
    }

    // Only the 4 held subscriber references remain for seq 0.
    assert_eq!(seq0_held.len(), 4);
    assert!(!seq0_held[0].is_unique());
    seq0_held.pop();
    assert!(!seq0_held[0].is_unique());
    seq0_held.pop();
    assert!(!seq0_held[0].is_unique());
    seq0_held.pop();
    assert!(
        seq0_held[0].is_unique(),
        "shared batch buffer must drop to refcount 1 as soon as earlier subscribers finish"
    );
}

fn expected_store_batch(
    seq: u64,
    event_id: u64,
    ts: f64,
    hashes: &[i64],
    incarnation: u64,
    replayed: bool,
    load: Option<common::EngineLoad>,
) -> common::KvEventBatch {
    let blocks = hashes
        .iter()
        .enumerate()
        .map(|(i, &block_hash)| common::KvBlock {
            block_hash,
            token_ids: vec![(i as u32) * 2, (i as u32) * 2 + 1],
            block_size: 2,
            lora_id: None,
            cache_level: None,
            extra_keys: Vec::new(),
        })
        .collect();
    common::KvEventBatch {
        sequence_number: seq,
        timestamp: ts,
        events: vec![common::KvCacheEvent {
            event_id,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                blocks,
                parent_block_hash: None,
                tier: Some(KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                locality: Some(KvCacheLocality::Local as i32),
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

fn expected_stub_load(sample: u64, running: u32, waiting: u32, age_ms: u32) -> common::EngineLoad {
    let mut record = common::EngineLoad {
        running_requests: running,
        waiting_requests: waiting,
        waiting_uncached_tokens: Some(4_096),
        token_usage: 0.25,
        gen_throughput: 1_200.0,
        max_running_requests: 64,
        age_ms,
        sample,
        load_only: false,
        cache_hit_rate: Some(0.5),
        num_used_tokens: Some(1_024),
        max_total_num_tokens: Some(4_096),
        ..Default::default()
    };
    if sample > 1 {
        smg_grpc_client::engine_load::core_only(&mut record);
    }
    record
}

#[tokio::test]
async fn wire_streams_match_prost_for_1_2_and_8_subscribers_slow_lagged_and_leaving() {
    use prost::Message;

    for subscribers in [1usize, 2, 8] {
        LIVE_CHANNEL_FOR_TEST.with(|cap| cap.set(4));
        let loads = StubLoads::new(4, 1);
        let mut lab = start_lab_with_loads_at(
            Arc::clone(&loads),
            Duration::from_secs(60),
            Duration::from_secs(60),
            Duration::from_secs(60),
            false,
        )
        .await;
        LIVE_CHANNEL_FOR_TEST.with(|cap| cap.set(LIVE_CHANNEL));

        // Publish seq 0..=2 with known payloads so every batch is checked against an independent
        // reference KvEventBatch rather than its own decoded output.
        lab.prime_with(&store_payload(1.0, &[10], None)).await;
        assert_eq!(lab.relay.counts().relayed, 1);
        for seq in 1..=2u64 {
            lab.publish(
                seq,
                &store_payload(seq as f64 + 1.0, &[10 + seq as i64], None),
            )
            .await;
        }
        wait_relayed(&lab.relay, 3).await;
        let expected_incarnation = lab.relay.shared.global().incarnation;
        assert_ne!(expected_incarnation, 0);

        let mut fast: Vec<_> = (0..subscribers)
            .map(|_| {
                lab.relay
                    .subscribe_wire(common::SubscribeKvEventsRequest::default())
                    .expect("fast subscribe")
            })
            .collect();
        let mut slow = lab
            .relay
            .subscribe_wire(common::SubscribeKvEventsRequest::default())
            .expect("slow subscribe");
        let mut leaving = Some(
            lab.relay
                .subscribe_wire(common::SubscribeKvEventsRequest::default())
                .expect("leaving subscribe"),
        );

        let mut fast_samples = vec![0u64; subscribers];
        let mut slow_samples = 0u64;
        let mut leaving_samples = 0u64;

        let check_against_reference = |wire: WireKvEventBatch,
                                       seq: u64,
                                       ts: f64,
                                       hashes: &[i64],
                                       replayed: bool,
                                       sample_counter: &mut u64,
                                       must_carry_load: bool|
         -> *const u8 {
            let WireKvEventBatch::PreEncoded {
                ref prefix,
                ref load,
                ..
            } = wire
            else {
                panic!("expected PreEncoded event batch for seq {seq}");
            };
            let ptr = prefix.as_ptr();
            let expected_load = if let Some(actual_load) = load {
                assert!(actual_load.age_ms <= 5_000, "unexpected queue age");
                *sample_counter += 1;
                Some(expected_stub_load(
                    *sample_counter,
                    4,
                    1,
                    actual_load.age_ms,
                ))
            } else {
                assert!(
                    !must_carry_load,
                    "seq {seq} must carry an initial load stamp"
                );
                None
            };
            let expected = expected_store_batch(
                seq,
                seq + 1,
                ts,
                hashes,
                expected_incarnation,
                replayed,
                expected_load,
            );
            let encoded = encode_wire(wire);
            assert_eq!(
                encoded,
                expected.encode_to_vec(),
                "wire bytes for seq {seq} must match independent prost reference ({subscribers} subs)"
            );
            ptr
        };

        // Drain initial history 0..=2 on all streams.
        for seq in 0..=2u64 {
            let ts = seq as f64 + 1.0;
            let hashes = [10 + seq as i64];
            let mut shared_ptr = None;
            for (idx, stream) in fast.iter_mut().enumerate() {
                let wire = read_wire(stream, Some(&mut fast_samples[idx])).await;
                let ptr = check_against_reference(
                    wire,
                    seq,
                    ts,
                    &hashes,
                    true,
                    &mut fast_samples[idx],
                    seq == 0,
                );
                if let Some(first) = shared_ptr {
                    assert_eq!(ptr, first);
                } else {
                    shared_ptr = Some(ptr);
                }
            }
            let slow_wire = read_wire(&mut slow, Some(&mut slow_samples)).await;
            let sptr = check_against_reference(
                slow_wire,
                seq,
                ts,
                &hashes,
                true,
                &mut slow_samples,
                seq == 0,
            );
            assert_eq!(Some(sptr), shared_ptr);

            let leaving_wire =
                read_wire(leaving.as_mut().expect("open"), Some(&mut leaving_samples)).await;
            let lptr = check_against_reference(
                leaving_wire,
                seq,
                ts,
                &hashes,
                true,
                &mut leaving_samples,
                seq == 0,
            );
            assert_eq!(Some(lptr), shared_ptr);
        }

        // Publish 10 live batches (>2x live channel capacity 4) while `slow` does not read.
        // Drop `leaving` halfway through batch 5 after half of `fast` have read it.
        for seq in 3..=12u64 {
            let ts = seq as f64 + 1.0;
            let hashes = [100 + seq as i64, 200 + seq as i64];
            lab.publish(seq, &store_payload(ts, &hashes, None)).await;
            let mut shared_ptr = None;
            for (idx, stream) in fast.iter_mut().enumerate() {
                let wire = read_wire(stream, Some(&mut fast_samples[idx])).await;
                let ptr = check_against_reference(
                    wire,
                    seq,
                    ts,
                    &hashes,
                    false,
                    &mut fast_samples[idx],
                    false,
                );
                if let Some(first) = shared_ptr {
                    assert_eq!(ptr, first);
                } else {
                    shared_ptr = Some(ptr);
                }
                if seq == 5 && idx == subscribers / 2 {
                    drop(leaving.take());
                }
            }
            if seq < 5 {
                let leaving_wire =
                    read_wire(leaving.as_mut().expect("open"), Some(&mut leaving_samples)).await;
                let lptr = check_against_reference(
                    leaving_wire,
                    seq,
                    ts,
                    &hashes,
                    false,
                    &mut leaving_samples,
                    false,
                );
                assert_eq!(Some(lptr), shared_ptr);
            }
        }

        // `slow` lagged on the broadcast channel and refills from history with `replayed = false`.
        for seq in 3..=12u64 {
            let ts = seq as f64 + 1.0;
            let hashes = [100 + seq as i64, 200 + seq as i64];
            let slow_wire = read_wire(&mut slow, Some(&mut slow_samples)).await;
            let _ = check_against_reference(
                slow_wire,
                seq,
                ts,
                &hashes,
                false,
                &mut slow_samples,
                false,
            );
        }
        assert!(
            lab.relay.counts().subscribers_lagged >= 1,
            "slow subscriber must lag and refill ({subscribers} subscribers)"
        );
        assert!(fast_samples.iter().all(|&n| n >= 1));
        assert!(slow_samples >= 1);
    }

    // A subscriber lagged past the evicted history window receives DATA_LOSS while fast streams go on.
    LIVE_CHANNEL_FOR_TEST.with(|cap| cap.set(2));
    let mut lab = start_lab(3, false).await;
    LIVE_CHANNEL_FOR_TEST.with(|cap| cap.set(LIVE_CHANNEL));
    lab.prime_with(&store_payload(1.0, &[10], None)).await;
    assert_eq!(lab.relay.counts().relayed, 1);
    let inc = lab.relay.shared.global().incarnation;
    let mut fast = lab
        .relay
        .subscribe_wire(common::SubscribeKvEventsRequest::default())
        .expect("fast");
    let mut lagged = lab
        .relay
        .subscribe_wire(common::SubscribeKvEventsRequest::default())
        .expect("lagged");
    assert_eq!(
        encode_wire(read_wire(&mut fast, None).await),
        expected_store_batch(0, 1, 1.0, &[10], inc, true, None).encode_to_vec()
    );
    assert_eq!(
        encode_wire(read_wire(&mut lagged, None).await),
        expected_store_batch(0, 1, 1.0, &[10], inc, true, None).encode_to_vec()
    );
    for seq in 1..=8u64 {
        let ts = seq as f64 + 1.0;
        let hashes = [seq as i64];
        lab.publish(seq, &store_payload(ts, &hashes, None)).await;
        let bytes = encode_wire(read_wire(&mut fast, None).await);
        assert_eq!(
            bytes,
            expected_store_batch(seq, seq + 1, ts, &hashes, inc, false, None).encode_to_vec()
        );
    }
    let err = timeout(Duration::from_secs(5), lagged.next())
        .await
        .expect("lagged ends")
        .expect("error item")
        .err()
        .expect("DATA_LOSS expected");
    assert_eq!(err.code(), tonic::Code::DataLoss);
}

#[derive(Clone, Copy, Default)]
struct RawRequestBytesCodec;

impl tonic::codec::Codec for RawRequestBytesCodec {
    type Encode = Vec<u8>;
    type Decode = common::KvEventBatch;
    type Encoder = RawVecEncoder;
    type Decoder = smg_grpc_client::codec::FrameDecoder<common::KvEventBatch>;

    fn encoder(&mut self) -> Self::Encoder {
        RawVecEncoder
    }

    fn decoder(&mut self) -> Self::Decoder {
        Default::default()
    }
}

#[derive(Clone, Copy)]
struct RawVecEncoder;

impl tonic::codec::Encoder for RawVecEncoder {
    type Item = Vec<u8>;
    type Error = Status;

    fn encode(
        &mut self,
        item: Self::Item,
        buf: &mut tonic::codec::EncodeBuf<'_>,
    ) -> Result<(), Status> {
        use bytes::BufMut as _;
        buf.reserve(item.len());
        buf.put_slice(&item);
        Ok(())
    }
}

#[tokio::test]
async fn wire_grpc_accepts_over_64k_request_for_events_and_loads_only() {
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use prost::Message;
    use tonic::codegen::http::uri::PathAndQuery;

    use crate::{ServicerConfig, VllmModelInfo, VllmServicerConfig, VllmServicerServer};

    let mut publisher = PubSocket::new();
    let pub_endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("bind")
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
    .expect("start");
    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        EngineCoreReadyResponse {
            data_parallel_rank: 0,
            vllm_version: "0.33.0".to_string(),
            ..default_ready_response()
        },
    )
    .await
    .expect("handshake");
    timeout(Duration::from_secs(10), async {
        while !server.engine_ready() || !server.kv_relay_subscribed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("ready");

    let channel = tonic::transport::Channel::from_shared(format!("http://{}", server.address()))
        .expect("uri")
        .connect()
        .await
        .expect("connect");

    let padded_request = |loads_only: bool| -> Vec<u8> {
        let mut raw = common::SubscribeKvEventsRequest {
            loads_only,
            ..Default::default()
        }
        .encode_to_vec();
        // Append 70,000 bytes as unknown protobuf field 99 (length-delimited).
        prost::encoding::encode_key(99, prost::encoding::WireType::LengthDelimited, &mut raw);
        prost::encoding::encode_varint(70_000, &mut raw);
        raw.resize(raw.len() + 70_000, 0);
        raw
    };

    // Unrelated/bogus service paths must not mount SubscribeKvEvents.
    for bogus in ["//SubscribeKvEvents", "/xyzzy/SubscribeKvEvents"] {
        let mut grpc = tonic::client::Grpc::new(channel.clone());
        grpc.ready().await.expect("ready");
        let err = grpc
            .server_streaming(
                tonic::Request::new(Vec::new()),
                PathAndQuery::from_static(bogus),
                RawRequestBytesCodec,
            )
            .await
            .expect_err("bogus path must be rejected");
        assert_eq!(err.code(), tonic::Code::Unimplemented, "{bogus}");
    }

    let path = PathAndQuery::from_static("/vllm.grpc.engine.VllmEngine/SubscribeKvEvents");

    // 1. Over-64 KiB request with loads_only = false must succeed and stream live batches.
    let mut grpc_ev = tonic::client::Grpc::new(channel.clone());
    grpc_ev.ready().await.expect("ready");
    let mut ev_stream = grpc_ev
        .server_streaming(
            tonic::Request::new(padded_request(false)),
            path.clone(),
            RawRequestBytesCodec,
        )
        .await
        .expect("70 KB event SubscribeKvEvents must succeed")
        .into_inner();
    let payload = store_payload(1.0, &[42], None);
    let mut saw_seq0 = false;
    for _ in 0..500 {
        let mut msg = ZmqMessage::from(b"kv".to_vec());
        msg.push_back(0u64.to_be_bytes().to_vec().into());
        msg.push_back(payload.clone().into());
        publisher.send(msg).await.expect("publish");
        if let Ok(Ok(Some(batch))) = timeout(Duration::from_millis(20), ev_stream.message()).await {
            if !batch.events.is_empty() && batch.sequence_number == 0 {
                assert_eq!(stored_hashes(&batch), vec![(None, vec![42])]);
                saw_seq0 = true;
                break;
            }
        }
    }
    assert!(saw_seq0, "70 KB SubscribeKvEvents received seq 0");

    // 2. Over-64 KiB request with loads_only = true must succeed and emit a load_only record.
    let mut grpc_load = tonic::client::Grpc::new(channel);
    grpc_load.ready().await.expect("ready");
    let mut load_stream = grpc_load
        .server_streaming(
            tonic::Request::new(padded_request(true)),
            path,
            RawRequestBytesCodec,
        )
        .await
        .expect("70 KB loads_only SubscribeKvEvents must succeed")
        .into_inner();
    let record = timeout(Duration::from_secs(5), load_stream.message())
        .await
        .expect("load record in time")
        .expect("load stream ok")
        .expect("load stream open");
    assert!(
        load_only_marker(&record),
        "expected load_only batch: {record:?}"
    );
    assert!(record.events.is_empty());

    drop(ev_stream);
    drop(load_stream);
    server.stop(Duration::from_secs(5)).expect("stop");
}

#[tokio::test]
async fn wire_tokenspeed_encode_role_mounts_kv_events_only_on_scheduler() {
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use tonic::codegen::http::uri::PathAndQuery;

    use crate::{
        ServicerConfig, TokenSpeedModelInfo, TokenSpeedServicerConfig, TokenSpeedServicerServer,
    };

    let mut publisher = PubSocket::new();
    let pub_endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("bind")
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
    let model = TokenSpeedModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        tokenizer_path: "org/model".to_string(),
        max_context_length: 4096,
        vocab_size: 1024,
        data_parallel_size: 1,
        kv_events_endpoint: pub_endpoint,
        kv_events_topic: "kv".to_string(),
        server_args_json: r#"{"model":"org/model","disaggregation_mode":"encode","encode_bootstrap_host":"10.0.0.9","disaggregation_bootstrap_port":8998}"#
            .to_string(),
        ..Default::default()
    };
    let server = TokenSpeedServicerServer::start(TokenSpeedServicerConfig { servicer, model })
        .expect("start");
    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        EngineCoreReadyResponse {
            data_parallel_rank: 0,
            num_gpu_blocks: 0,
            request_types: vec!["encode".to_string()],
            ..default_ready_response()
        },
    )
    .await
    .expect("handshake");
    timeout(Duration::from_secs(10), async {
        while !server.engine_ready() || !server.kv_relay_subscribed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("ready");

    let channel = tonic::transport::Channel::from_shared(format!("http://{}", server.address()))
        .expect("uri")
        .connect()
        .await
        .expect("connect");

    // TokenSpeedEncoder defines no SubscribeKvEvents RPC; bogus paths must also be Unimplemented.
    for rejected in [
        "/tokenspeed.grpc.encoder.TokenSpeedEncoder/SubscribeKvEvents",
        "//SubscribeKvEvents",
        "/xyzzy/SubscribeKvEvents",
    ] {
        let mut grpc = tonic::client::Grpc::new(channel.clone());
        grpc.ready().await.expect("ready");
        let err = grpc
            .server_streaming(
                tonic::Request::new(Vec::new()),
                PathAndQuery::from_static(rejected),
                RawRequestBytesCodec,
            )
            .await
            .expect_err("path must not expose SubscribeKvEvents");
        assert_eq!(err.code(), tonic::Code::Unimplemented, "{rejected}");
    }

    // TokenSpeedScheduler/SubscribeKvEvents must work on the scheduler service name.
    let mut grpc = tonic::client::Grpc::new(channel);
    grpc.ready().await.expect("ready");
    let mut stream = grpc
        .server_streaming(
            tonic::Request::new(Vec::new()),
            PathAndQuery::from_static(
                "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/SubscribeKvEvents",
            ),
            RawRequestBytesCodec,
        )
        .await
        .expect("scheduler SubscribeKvEvents must succeed")
        .into_inner();
    let payload = store_payload(1.0, &[77], None);
    let mut saw_seq0 = false;
    for _ in 0..500 {
        let mut msg = ZmqMessage::from(b"kv".to_vec());
        msg.push_back(0u64.to_be_bytes().to_vec().into());
        msg.push_back(payload.clone().into());
        publisher.send(msg).await.expect("publish");
        if let Ok(Ok(Some(batch))) = timeout(Duration::from_millis(20), stream.message()).await {
            if !batch.events.is_empty() && batch.sequence_number == 0 {
                assert_eq!(stored_hashes(&batch), vec![(None, vec![77])]);
                saw_seq0 = true;
                break;
            }
        }
    }
    assert!(saw_seq0, "scheduler SubscribeKvEvents received seq 0");

    drop(stream);
    server.stop(Duration::from_secs(5)).expect("stop");
}

#[tokio::test(start_paused = true)]
async fn wire_mounted_route_flushes_loads_only_per_rank_under_backpressure() {
    use std::{future::poll_fn, pin::Pin};

    use bytes::Buf as _;
    use engine_zmq_adapter::EosTokenIds;
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;
    use prost::Message as _;
    use tonic::{
        body::Body,
        codegen::{Body as _, Service as _},
        server::{Grpc, ServerStreamingService},
        service::Routes,
    };

    use crate::{
        load_report::ReportedSample,
        metrics::{Identity, ServicerMetrics},
    };

    struct TwoRankState {
        shared: ServicerShared,
        records: [common::EngineLoad; 2],
        measured_at: tokio::time::Instant,
    }

    impl crate::servicer::WireState for TwoRankState {
        fn shared(&self) -> &ServicerShared {
            &self.shared
        }
    }

    impl RankLoads for TwoRankState {
        fn rank_load_with_status(
            &self,
            dp_rank: Option<i32>,
        ) -> Option<(common::EngineLoad, Sample)> {
            let idx = usize::try_from(dp_rank?).ok()?;
            let record = self.records.get(idx)?.clone();
            Some((
                record,
                Some(ReportedSample {
                    received_at: self.shared.started,
                    age: Duration::from_millis(self.records[idx].age_ms.into()),
                    measured_at: self.measured_at,
                }),
            ))
        }

        fn engine_link(&self) -> &EngineLink {
            &self.shared.engine
        }

        fn rank_count(&self) -> usize {
            2
        }
    }

    struct FallbackMethod(Arc<TwoRankState>);

    impl ServerStreamingService<common::SubscribeKvEventsRequest> for FallbackMethod {
        type Response = common::KvEventBatch;
        type ResponseStream = BoxStream<common::KvEventBatch>;
        type Future = std::future::Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

        fn call(&mut self, req: tonic::Request<common::SubscribeKvEventsRequest>) -> Self::Future {
            std::future::ready(crate::rpc::subscribe_kv_events(
                &self.0,
                req,
                "custom-disabled-msg",
            ))
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs"), ep("in"), ep("out"));
    let ready_rank = |dp_rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: dp_rank,
        data_parallel_size: 2,
        ..default_ready_response()
    };
    let (client, e0, e1) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            2,
            "test-model".into(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(&hs, EngineId::from_engine_index(0), ready_rank(0)),
        connect_to_frontend(&hs, EngineId::from_engine_index(1), ready_rank(1)),
    );
    let client = client.expect("client");
    let (_e0, _e1) = (e0.expect("e0"), e1.expect("e1"));

    let transport = Arc::new(MpscZmqTransport::default());
    let _tx = transport.add_live_channel("inproc://loads-only-flush");
    let relay = KvEventRelay::with_transport(
        RelayConfig::from_sources(
            vec![RankSource {
                rank: 0,
                endpoint: "inproc://loads-only-flush".into(),
                replay_endpoint: None,
                topic: None,
            }],
            "kv",
        ),
        None,
        transport,
    );
    let metrics = ServicerMetrics::new(
        &Identity {
            model: "m".to_string(),
            wire: "test",
            ranks: 2,
            max_model_len: 8,
            matches_string_stops: false,
            processes_media: false,
            reports_cache_hits: false,
            serves_realtime: false,
        },
        false,
    )
    .expect("metrics");
    let shared = ServicerShared::new(Some(Arc::clone(&relay)), metrics, None, None);
    assert!(shared.engine.client.set(client).is_ok());
    shared.set_serving(true);
    let state = Arc::new(TwoRankState {
        shared,
        records: [
            common::EngineLoad {
                running_requests: 1,
                age_ms: 10,
                ..Default::default()
            },
            common::EngineLoad {
                running_requests: 2,
                age_ms: 25,
                ..Default::default()
            },
        ],
        measured_at: tokio::time::Instant::now(),
    });

    let fallback_state = Arc::clone(&state);
    let base_routes = Routes::from(axum::Router::new().route(
        "/test.Svc/{*rest}",
        axum::routing::any(move |req: axum::extract::Request| {
            let state = Arc::clone(&fallback_state);
            async move {
                use axum::response::IntoResponse as _;
                Grpc::new(smg_grpc_client::codec::SizedProstCodec::default())
                    .server_streaming(FallbackMethod(state), req.map(Body::new))
                    .await
                    .into_response()
            }
        }),
    ));
    let mut mounted = crate::servicer::mount_subscribe_kv_events(
        base_routes,
        "test.Svc",
        Arc::clone(&state),
        "vLLM",
    )
    .into_axum_router();

    let req_payload = common::SubscribeKvEventsRequest {
        loads_only: true,
        ..Default::default()
    }
    .encode_to_vec();
    let mut frame = Vec::with_capacity(5 + req_payload.len());
    frame.push(0);
    frame.extend_from_slice(&(req_payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&req_payload);
    let http_req = axum::extract::Request::builder()
        .method("POST")
        .uri("/test.Svc/SubscribeKvEvents")
        .header("content-type", "application/grpc")
        .body(axum::body::Body::from(frame))
        .expect("http req");

    let Ok(()) = poll_fn(|cx| {
        <axum::Router as tonic::codegen::Service<axum::extract::Request>>::poll_ready(
            &mut mounted,
            cx,
        )
    })
    .await;
    let Ok(resp) = mounted.call(http_req).await;
    let mut body = Box::pin(resp.into_body());

    fn decode_grpc_frames(mut raw: bytes::Bytes) -> Vec<common::KvEventBatch> {
        let mut out = Vec::new();
        while raw.has_remaining() {
            assert_eq!(raw.get_u8(), 0);
            let len = usize::try_from(raw.get_u32()).expect("len");
            out.push(common::KvEventBatch::decode(raw.split_to(len)).expect("valid batch"));
        }
        out
    }

    let f0 = timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::as_mut(&mut body).poll_frame(cx)),
    )
    .await
    .expect("f0 in time")
    .expect("open")
    .expect("f0")
    .into_data()
    .expect("f0 data");
    let first = decode_grpc_frames(f0);
    assert_eq!(
        first.len(),
        1,
        "mounted route must flush rank 0 alone before rank 1 under backpressure"
    );
    assert_eq!(first[0].dp_rank, Some(0));
    assert_eq!(first[0].load.as_ref().expect("r0 load").age_ms, 10);

    tokio::time::advance(Duration::from_millis(200)).await;
    let f1 = timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::as_mut(&mut body).poll_frame(cx)),
    )
    .await
    .expect("f1 in time")
    .expect("open")
    .expect("f1")
    .into_data()
    .expect("f1 data");
    let second = decode_grpc_frames(f1);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].dp_rank, Some(1));
    assert_eq!(
        second[0].load.as_ref().expect("r1 load").age_ms,
        225,
        "rank 1 must be sampled after the 200ms backpressure wait"
    );
}

#[tokio::test]
async fn wire_mounted_route_resolves_relay_after_admission_across_replacement_and_disable() {
    use std::{future::poll_fn, pin::Pin, sync::atomic::AtomicUsize};

    use bytes::Buf as _;
    use engine_zmq_adapter::EosTokenIds;
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;
    use prost::Message as _;
    use tonic::{
        body::Body,
        codegen::{Body as _, Service as _},
        server::{Grpc, ServerStreamingService},
        service::Routes,
    };

    use crate::metrics::{Identity, ServicerMetrics};

    struct TestState(ServicerShared, Option<&'static str>);
    impl crate::servicer::WireState for TestState {
        fn shared(&self) -> &ServicerShared {
            &self.0
        }

        fn kv_events_override(&self) -> (Option<&'static str>, Option<&str>) {
            (None, self.1)
        }
    }
    impl RankLoads for TestState {
        fn rank_load_with_status(&self, _: Option<i32>) -> Option<(common::EngineLoad, Sample)> {
            None
        }

        fn engine_link(&self) -> &EngineLink {
            &self.0.engine
        }

        fn rank_count(&self) -> usize {
            1
        }
    }

    struct FallbackMethod(Arc<TestState>, Arc<AtomicUsize>);
    impl ServerStreamingService<common::SubscribeKvEventsRequest> for FallbackMethod {
        type Response = common::KvEventBatch;
        type ResponseStream = BoxStream<common::KvEventBatch>;
        type Future = std::future::Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

        fn call(&mut self, req: tonic::Request<common::SubscribeKvEventsRequest>) -> Self::Future {
            self.1.fetch_add(1, Ordering::Relaxed);
            std::future::ready(crate::rpc::subscribe_kv_events(
                &self.0,
                req,
                "custom-disabled-msg",
            ))
        }
    }

    let fallback_calls = Arc::new(AtomicUsize::new(0));
    let make_mounted = |state: Arc<TestState>, engine: &'static str| {
        let fb = Arc::clone(&state);
        let calls = Arc::clone(&fallback_calls);
        let base = Routes::from(axum::Router::new().route(
            "/test.Svc/{*rest}",
            axum::routing::any(move |req: axum::extract::Request| {
                let s = Arc::clone(&fb);
                let c = Arc::clone(&calls);
                async move {
                    use axum::response::IntoResponse as _;
                    Grpc::new(smg_grpc_client::codec::SizedProstCodec::default())
                        .server_streaming(FallbackMethod(s, c), req.map(Body::new))
                        .await
                        .into_response()
                }
            }),
        ));
        crate::servicer::mount_subscribe_kv_events(base, "test.Svc", state, engine)
            .into_axum_router()
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs"), ep("in"), ep("out"));
    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            1,
            "test-model".into(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(
            &hs,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    let client = client.expect("client");
    let _engine = engine.expect("engine");

    // Case A: request enters while boot_relay is active & engine not yet ready; handshake replaces
    // boot_relay with handshake_relay and sets engine client before the request frame finishes.
    let transport = Arc::new(MpscZmqTransport::default());
    let boot_tx = transport.add_live_channel("inproc://boot-relay");
    let hs_tx = transport.add_live_channel("inproc://hs-relay");
    let boot_relay = KvEventRelay::with_transport(
        RelayConfig::from_sources(
            vec![RankSource {
                rank: 0,
                endpoint: "inproc://boot-relay".into(),
                replay_endpoint: None,
                topic: None,
            }],
            "kv",
        ),
        None,
        Arc::clone(&transport) as Arc<dyn ZmqFrameTransport>,
    );
    let hs_relay = KvEventRelay::with_transport(
        RelayConfig::from_sources(
            vec![RankSource {
                rank: 0,
                endpoint: "inproc://hs-relay".into(),
                replay_endpoint: None,
                topic: None,
            }],
            "kv",
        ),
        None,
        Arc::clone(&transport) as Arc<dyn ZmqFrameTransport>,
    );
    boot_relay.start();
    hs_relay.start();
    yield_until("boot subscribed", || boot_relay.subscribed()).await;
    yield_until("hs subscribed", || hs_relay.subscribed()).await;

    let metrics = ServicerMetrics::new(
        &Identity {
            model: "m".to_string(),
            wire: "test",
            ranks: 1,
            max_model_len: 8,
            matches_string_stops: false,
            processes_media: false,
            reports_cache_hits: false,
            serves_realtime: false,
        },
        false,
    )
    .expect("metrics");
    let state = Arc::new(TestState(
        ServicerShared::new(Some(Arc::clone(&boot_relay)), metrics, None, None),
        Some("custom-disabled-msg"),
    ));
    let mut mounted = make_mounted(Arc::clone(&state), "vLLM");
    let (body_tx, body_rx) = mpsc::unbounded_channel::<Result<bytes::Bytes, axum::Error>>();
    let req = axum::extract::Request::builder()
        .method("POST")
        .uri("/test.Svc/SubscribeKvEvents")
        .header("content-type", "application/grpc")
        .body(axum::body::Body::from_stream(
            tokio_stream::wrappers::UnboundedReceiverStream::new(body_rx),
        ))
        .expect("req");
    let Ok(()) = poll_fn(|cx| {
        <axum::Router as tonic::codegen::Service<axum::extract::Request>>::poll_ready(
            &mut mounted,
            cx,
        )
    })
    .await;
    let mut call_fut = Box::pin(mounted.call(req));
    assert!(futures::poll!(&mut call_fut).is_pending());

    // Simulate handshake replacing boot_relay with hs_relay before admission completes.
    let _ = state.0.store_kv_relay(Arc::clone(&hs_relay));
    assert!(state.0.engine.client.set(client).is_ok());
    state.0.set_serving(true);
    body_tx
        .send(Ok(bytes::Bytes::from_static(&[0, 0, 0, 0, 0])))
        .expect("send frame");
    drop(body_tx);

    let Ok(resp) = call_fut.await;
    boot_tx
        .send(Ok(live_frame(b"kv", 0, &store_payload(1.0, &[111], None))))
        .expect("boot pub");
    hs_tx
        .send(Ok(live_frame(b"kv", 0, &store_payload(1.0, &[222], None))))
        .expect("hs pub");
    let mut resp_body = Box::pin(resp.into_body());
    let mut raw = timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::as_mut(&mut resp_body).poll_frame(cx)),
    )
    .await
    .expect("batch arrived")
    .expect("open")
    .expect("frame ok")
    .into_data()
    .expect("data");
    assert_eq!(raw.get_u8(), 0);
    let len = usize::try_from(raw.get_u32()).expect("len");
    let batch = common::KvEventBatch::decode(raw.split_to(len)).expect("decodes");
    assert_eq!(
        stored_hashes(&batch),
        vec![(None, vec![222])],
        "subscription spanning handshake must attach to handshake_relay, never revoked boot_relay"
    );
    assert_eq!(
        fallback_calls.load(Ordering::Relaxed),
        0,
        "ready event subscription must use KvEventCodec rather than falling back"
    );

    // Case B: request enters while relay is active; handshake disables the relay before frame lands.
    let (body_tx2, body_rx2) = mpsc::unbounded_channel::<Result<bytes::Bytes, axum::Error>>();
    let req2 = axum::extract::Request::builder()
        .method("POST")
        .uri("/test.Svc/SubscribeKvEvents")
        .header("content-type", "application/grpc")
        .body(axum::body::Body::from_stream(
            tokio_stream::wrappers::UnboundedReceiverStream::new(body_rx2),
        ))
        .expect("req2");
    let Ok(()) = poll_fn(|cx| {
        <axum::Router as tonic::codegen::Service<axum::extract::Request>>::poll_ready(
            &mut mounted,
            cx,
        )
    })
    .await;
    let mut call_fut2 = Box::pin(mounted.call(req2));
    assert!(futures::poll!(&mut call_fut2).is_pending());

    state.0.disable_kv_relay();
    body_tx2
        .send(Ok(bytes::Bytes::from_static(&[0, 0, 0, 0, 0])))
        .expect("send frame 2");
    drop(body_tx2);

    let Ok(resp2) = call_fut2.await;
    let status = Status::from_header_map(resp2.headers()).expect("grpc status header");
    assert_eq!(status.code(), tonic::Code::Unimplemented);
    assert_eq!(status.message(), "custom-disabled-msg");
    assert_eq!(
        fallback_calls.load(Ordering::Relaxed),
        0,
        "Disabled refusal must be served directly by SubscribeKvEventsMethod::call"
    );

    // Case C: engine-specific default disabled messages across all 4 engine names and Pending.
    for (engine_name, expected_msg) in [
        ("vLLM", VLLM_DISABLED_MESSAGE),
        ("SGLang", SGLANG_DISABLED_MESSAGE),
        ("TensorRT-LLM", TRTLLM_DISABLED_MESSAGE),
        ("TokenSpeed", TOKENSPEED_DISABLED_MESSAGE),
    ] {
        let dir_c = tempfile::tempdir().expect("tempdir");
        let ep_c = |name: &str| format!("ipc://{}", dir_c.path().join(name).display());
        let (hs_c, inp_c, out_c) = (ep_c("hs"), ep_c("in"), ep_c("out"));
        let (client_c, engine_c) = tokio::join!(
            ZmqEngineClient::connect(
                &hs_c,
                &inp_c,
                &out_c,
                1,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            connect_to_frontend(
                &hs_c,
                EngineId::from_engine_index(0),
                default_ready_response()
            ),
        );
        let client_c = client_c.expect("client_c");
        let _engine_c = engine_c.expect("engine_c");
        let metrics_c = ServicerMetrics::new(
            &Identity {
                model: "m".to_string(),
                wire: "test",
                ranks: 1,
                max_model_len: 8,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
                serves_realtime: false,
            },
            false,
        )
        .expect("metrics");
        let shared_c = ServicerShared::new(KvRelayState::Pending, metrics_c, None, None);
        assert!(shared_c.engine.client.set(client_c).is_ok());
        shared_c.set_serving(true);
        let state_c = Arc::new(TestState(shared_c, None));
        let mut mounted_c = make_mounted(Arc::clone(&state_c), engine_name);

        let send_empty = |router: &mut axum::Router| {
            let req = axum::extract::Request::builder()
                .method("POST")
                .uri("/test.Svc/SubscribeKvEvents")
                .header("content-type", "application/grpc")
                .body(axum::body::Body::from(bytes::Bytes::from_static(&[0; 5])))
                .expect("req");
            let mut router = router.clone();
            async move {
                let Ok(()) = poll_fn(|cx| {
                    <axum::Router as tonic::codegen::Service<axum::extract::Request>>::poll_ready(
                        &mut router,
                        cx,
                    )
                })
                .await;
                let Ok(resp) = router.call(req).await;
                Status::from_header_map(resp.headers()).expect("grpc status")
            }
        };

        let pending_status = send_empty(&mut mounted_c).await;
        assert_eq!(pending_status.code(), tonic::Code::Unavailable);
        assert_eq!(
            pending_status.message(),
            "engine is still connecting; KV-event publishers are not yet known"
        );

        state_c.0.disable_kv_relay();
        let disabled_status = send_empty(&mut mounted_c).await;
        assert_eq!(disabled_status.code(), tonic::Code::Unimplemented);
        assert_eq!(disabled_status.message(), expected_msg, "{engine_name}");
    }
    assert_eq!(fallback_calls.load(Ordering::Relaxed), 0);

    // Case D: requests with grpc-encoding header or compressed flag bypass peek and hit fallback.
    for (with_header, body_bytes, expected_code) in [
        (true, &[0u8; 5][..], tonic::Code::Unimplemented),
        (false, &[1, 0, 0, 0, 0][..], tonic::Code::Internal),
    ] {
        let mut builder = axum::extract::Request::builder()
            .method("POST")
            .uri("/test.Svc/SubscribeKvEvents")
            .header("content-type", "application/grpc");
        if with_header {
            builder = builder.header("grpc-encoding", "gzip");
        }
        let req_d = builder
            .body(axum::body::Body::from(bytes::Bytes::copy_from_slice(
                body_bytes,
            )))
            .expect("req_d");
        let Ok(()) = poll_fn(|cx| {
            <axum::Router as tonic::codegen::Service<axum::extract::Request>>::poll_ready(
                &mut mounted,
                cx,
            )
        })
        .await;
        let Ok(resp_d) = mounted.call(req_d).await;
        let status_d = Status::from_header_map(resp_d.headers()).expect("grpc status");
        assert_eq!(status_d.code(), expected_code);
        assert_ne!(status_d.message(), "custom-disabled-msg");
        assert!(
            status_d.message().to_ascii_lowercase().contains("compress"),
            "unexpected compression status message: {}",
            status_d.message()
        );
    }
}

#[tokio::test]
async fn zero_subscriber_relay_skips_live_send() {
    let mut lab = start_lab(16, false).await;
    assert!(!lab.relay.shared.has_subscribers());
    lab.prime_with(&store_payload(1.0, &[10], None)).await;
    for seq in 1..=5u64 {
        lab.publish(
            seq,
            &store_payload(seq as f64 + 1.0, &[10 + seq as i64], None),
        )
        .await;
    }
    wait_relayed(&lab.relay, 6).await;
    assert!(
        !lab.relay.shared.has_subscribers(),
        "no subscribers should be active"
    );
    assert_eq!(
        lab.relay.live.len(),
        0,
        "relay must not enqueue batches onto the broadcast channel with zero subscribers"
    );

    // Subscribe, verify live channel receives batches while active, then drop and verify zero-sub
    // relays skip broadcasting again.
    let mut sub = lab
        .relay
        .subscribe_wire(common::SubscribeKvEventsRequest::default())
        .expect("subscribe");
    assert!(lab.relay.shared.has_subscribers());
    for _ in 0..6 {
        let _ = read_wire(&mut sub, None).await;
    }
    lab.publish(6, &store_payload(7.0, &[16], None)).await;
    wait_relayed(&lab.relay, 7).await;
    assert_eq!(lab.relay.live.len(), 1);
    let _ = read_wire(&mut sub, None).await;
    drop(sub);
    assert!(!lab.relay.shared.has_subscribers());

    lab.publish(7, &store_payload(8.0, &[17], None)).await;
    wait_relayed(&lab.relay, 8).await;
    assert_eq!(
        lab.relay.live.len(),
        0,
        "after last subscriber drops, relay must skip live channel sends again"
    );
}

#[tokio::test(start_paused = true)]
async fn subscriber_releases_replay_capacity_after_catch_up() {
    let (live_tx, _) = broadcast::channel(4);
    let (closed_tx, closed_rx) = watch::channel(false);
    let _keep_closed = closed_tx;
    let source_slot = Arc::new(LoadSourceSlot::new());
    let (_, source_installed) = watch::channel(());
    let mut replay = VecDeque::with_capacity(64);
    replay.push_back(EncodedBatch::new(&expected_store_batch(
        0,
        1,
        1.0,
        &[10],
        1,
        false,
        None,
    )));
    assert!(replay.capacity() >= 64);
    let mut direct = Subscriber {
        snapshot: SnapshotPhase::None,
        replay,
        refilled: false,
        pending_live: None,
        rx: live_tx.subscribe(),
        generation: 0,
        incarnation: 1,
        sent: BTreeMap::new(),
        ranks: vec![0],
        shared: Arc::new(RelayCore::new(1, 16, 64 << 20)),
        endpoint: "test".to_string(),
        done: false,
        source: source_slot,
        source_installed,
        engine_closed: Some(closed_rx),
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_secs(60),
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_backoff: Duration::from_secs(60),
        clocks: vec![RankClock::new()],
        subscribed_at: tokio::time::Instant::now(),
        next_tick: None,
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };
    let item = direct.next().await.expect("replayed item").expect("ok");
    assert!(matches!(item, WireKvEventBatch::PreEncoded { .. }));
    assert!(direct.replay.is_empty());
    assert_eq!(
        direct.replay.capacity(),
        0,
        "empty replay VecDeque must release its catch-up capacity"
    );
}
