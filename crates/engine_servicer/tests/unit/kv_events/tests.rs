use std::{
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use engine_zmq_client::mock_engine::MOCK_DEADLINE;
use futures::StreamExt;
use smg_grpc_client::common_proto::{kv_cache_event, KvCacheLocality, KvCacheTier};
use tokio::time::timeout;
use zeromq::{PubSocket, RouterSocket, SocketEvent};

use super::{golden, *};
use crate::{kv_state::CHUNK_BLOCKS, kv_wire::WireBatch, testing};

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
    let message = golden::frame(b"kv", 5, &payload);
    let (sequence, body) = split_frames(&message).expect("three frames");
    assert_eq!(sequence, 5);
    assert_eq!(body, payload.as_slice());

    let mut short = ZmqMessage::from(b"kv".to_vec());
    short.push_back(5u64.to_be_bytes().to_vec().into());
    assert!(split_frames(&short).is_none());

    let mut narrow = ZmqMessage::from(b"kv".to_vec());
    narrow.push_back(vec![1, 2].into());
    narrow.push_back(payload.into());
    assert_eq!(
        split_frames(&narrow).map(|(sequence, _)| sequence),
        Some(0x0102)
    );
}

struct Lab {
    publisher: PubSocket,
    router: Option<RouterSocket>,
    relay: Arc<KvEventRelay>,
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
async fn every_batch_a_subscriber_receives_carries_the_load_record() {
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
    // The first record carries the telemetry; the next event batch's
    // record on the same rank within `heartbeat_interval` is the core only.
    assert_eq!(record.cache_hit_rate, Some(0.5));
    assert_eq!(record.max_total_num_tokens, Some(4_096));
    let second = read(&mut stream).await;
    assert_eq!(record_of(&second).sample, 2);
    assert_eq!(record_of(&second).cache_hit_rate, None);
    assert_eq!(record_of(&second).max_total_num_tokens, None);
    lab.publish(2, &batch2).await;
    let live = read(&mut stream).await;
    assert_eq!((live.sequence_number, record_of(&live).sample), (2, 3));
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
    let r1_first = read(&mut ranked).await;
    assert_eq!(
        (
            r0_first.dp_rank,
            record_of(&r0_first).max_total_num_tokens,
            r0_second.dp_rank,
            record_of(&r0_second).max_total_num_tokens,
            r1_first.dp_rank,
            record_of(&r1_first).max_total_num_tokens,
        ),
        (Some(0), Some(4_096), Some(0), None, Some(1), Some(4_096))
    );
    let mut busy = start_lab_with_loads(
        StubLoads::new(4, 0),
        Duration::from_secs(10),
        Duration::from_millis(80),
        Duration::from_secs(10),
    )
    .await;
    let mut busy_stream = busy.subscribe(0).expect("history");
    assert_eq!(
        record_of(&read(&mut busy_stream).await).max_total_num_tokens,
        Some(4_096)
    );
    busy.publish(1, &golden::bytes(golden::BATCH1)).await;
    assert_eq!(
        record_of(&read(&mut busy_stream).await).max_total_num_tokens,
        None
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    busy.publish(2, &golden::bytes(golden::BATCH1)).await;
    assert_eq!(
        record_of(&read(&mut busy_stream).await).max_total_num_tokens,
        Some(4_096)
    );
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
        let batch1 = golden::bytes(golden::BATCH1);
        for _ in 0..250 {
            self.publish(0, &batch1).await;
            if self.relay.counts().relayed >= 1 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the relay never saw sequence 0");
    }

    fn subscribe(&self, cursor: u64) -> Result<BoxStream<common::KvEventBatch>, Status> {
        self.relay.subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: cursor,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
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
        ..RankRecord::new(10, usize::MAX, 1)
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
    let index = relay
        .config
        .sources
        .iter()
        .position(|source| Some(source.rank) == batch.dp_rank)
        .unwrap_or(0);
    let wakes = {
        let mut record = relay.shared.rank(index);
        let order = relay.preload_into(&mut record, batch);
        record.live.send_batch(batch.clone(), order)
    };
    wake_all(wakes);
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
    assert_eq!(
        tagged(&mut stream, 4).await,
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
    after.sort_by_key(|&(rank, _)| rank);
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
        released = lab.relay.shared.copies_in_flight() == 0 && {
            let global = lab.relay.shared.global();
            global.snapshot_build.strong_count() == 0 && global.counts.snapshots_abandoned == 1
        };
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
    lab.relay.shared.restart_rank(1, Some(1));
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
    assert_eq!(lab.relay.counts().subscribers_lagged, 2);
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
                let rank = (taken as usize) % (RANKS as usize);
                let started = Instant::now();
                drop(shared.rank(rank));
                let waited = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                worst_us.fetch_max(waited, Ordering::Relaxed);
                taken += 1;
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
    let live = timeout(MOCK_DEADLINE, async {
        loop {
            let batch = read(&mut stream).await;
            if !load_only_marker(&batch) {
                break batch;
            }
        }
    })
    .await
    .expect("live batch in time");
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
async fn the_time_budget_bounds_a_page_that_never_goes_quiet() {
    let (mut router, endpoint) = bare_replay_router().await;
    let engine = async {
        let request = router.recv().await.expect("request");
        let frames = replay_request_frames(&request, 0);
        for sequence in 0..500u64 {
            if router
                .send(replay_reply(&frames[0], sequence))
                .await
                .is_err()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        std::future::pending::<()>().await;
    };
    let started = Instant::now();
    let mut replay = Replay::new(
        &endpoint,
        0,
        None,
        Duration::from_millis(100),
        Duration::from_millis(80),
    );
    let relay = async {
        let mut received = 0;
        while let Some(page) = replay.next_page().await.expect("no error") {
            received += page.len();
        }
        received
    };
    let received = tokio::select! {
        received = relay => received,
        () = engine => unreachable!("the engine never returns"),
    };
    let took = started.elapsed();
    assert!(took < Duration::from_millis(1_500), "{took:?}");
    assert!(received > 0 && received < 100, "{received}");
    assert!(!replay.complete());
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

    let wakes = lab
        .relay
        .shared
        .rank(0)
        .live
        .send(Live::Restart { generation: 1 });
    wake_all(wakes);
    lab.publish(1, &store_payload(3.0, &[21], Some(20))).await;
    assert_eq!(read(&mut stream).await.sequence_number, 1);

    let wakes = lab
        .relay
        .shared
        .rank(0)
        .live
        .send(Live::Restart { generation: 2 });
    wake_all(wakes);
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
        })
        .expect("stream with pre-batch loads");
    let mut without_pre_batch = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
            content_hashes_only: false,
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
    };
    emit_batch(&relay, &rank0_batch(1));
    emit_batch(&relay, &rank0_batch(2));
    let wakes = relay
        .shared
        .rank(0)
        .live
        .send(Live::Failed("publisher lost".to_string()));
    wake_all(wakes);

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
    let core = RelayCore::new(2, 16, 1 << 20, 16);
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
    assert!(core.reserve_event_ids(&mut r1, 1) >= big + oversize);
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
    let core = RelayCore::new(3, 16, 1 << 20, 16);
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
    let core = RelayCore::new(3, 16, 1 << 20, 16);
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

fn synthetic_batch_for_rank(rank: i32, seq: u64, blocks: i64) -> common::KvEventBatch {
    common::KvEventBatch {
        dp_rank: Some(rank),
        ..synthetic_batch(seq, blocks)
    }
}

#[tokio::test]
async fn multi_rank_drop_and_restart_close_subscribers_cleanly() {
    let lab = start_rank_lab(4, 32).await;
    for r in 0..4 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(r, 0, 1));
    }
    let mut s1 = lab.subscribe(0).expect("s1");
    for _ in 0..4 {
        let _ = read(&mut s1).await;
    }
    let generation = lab.relay.shared.restart_rank(2, Some(2));
    assert_eq!(generation, 1);
    assert_eq!(read_error(&mut s1).await.code(), tonic::Code::DataLoss);
    read_end(&mut s1).await;

    let mut s2 = lab.subscribe(0).expect("s2");
    for _ in 0..3 {
        let _ = read(&mut s2).await;
    }
    drop(lab.relay);
    read_end(&mut s2).await;
}

#[tokio::test]
async fn multi_rank_lag_refills_each_lagged_rank_without_gaps() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let budget_lab = start_rank_lab(2, 16).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    let mut budget_sub = budget_lab.subscribe(0).expect("budget_sub");
    for seq in 0..3 {
        emit_batch(&budget_lab.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 0..3 {
        assert_eq!(read(&mut budget_sub).await.sequence_number, seq);
    }
    assert_eq!(budget_lab.relay.counts().subscribers_lagged, 1);

    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let lab = start_rank_lab(4, 64).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut stream = lab.subscribe(0).expect("sub");
    for seq in 0..10 {
        for r in 0..4 {
            emit_batch(&lab.relay, &synthetic_batch_for_rank(r, seq, 1));
        }
    }

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..40 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(lab.relay.counts().subscribers_lagged, 4);

    for r in 0..4 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(r, 10, 1));
    }
    for _ in 0..4 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }

    let expected: Vec<u64> = (0..=10).collect();
    for r in 0..4 {
        assert_eq!(seen[&r], expected, "rank {r} sequences");
    }
    assert_eq!(lab.relay.counts().subscribers_lagged, 4);
}

#[tokio::test]
async fn lagged_subscriber_drains_history_refill_before_eof_after_relay_drop() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(2));
    let lab = start_rank_lab(1, 8).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut stream = lab.subscribe(0).expect("sub");
    for seq in 0..=3 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    let shared = Arc::clone(&lab.relay.shared);
    drop(lab.relay);
    timeout(MOCK_DEADLINE, async {
        while shared.rank(0).live.tx.is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("rank 0 live sender closes after relay drop");
    assert!(shared.rank(0).live.tx.is_none());

    let mut seqs = Vec::new();
    while let Some(batch) = timeout(MOCK_DEADLINE, stream.next())
        .await
        .expect("EOF in time")
    {
        seqs.push(batch.expect("recovered batch").sequence_number);
    }
    assert_eq!(seqs, vec![0, 1, 2, 3]);
    assert_eq!(shared.counts().subscribers_lagged, 1);

    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(2));
    let multi = start_rank_lab(2, 8).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut multi_stream = multi.subscribe(0).expect("multi sub");
    for seq in 0..=3 {
        for r in 0..2 {
            emit_batch(&multi.relay, &synthetic_batch_for_rank(r, seq, 1));
        }
    }
    let multi_shared = Arc::clone(&multi.relay.shared);
    drop(multi.relay);
    timeout(MOCK_DEADLINE, async {
        while (0..2).any(|r| multi_shared.rank(r).live.tx.is_some()) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("all rank live senders close after relay drop");
    assert!((0..2).all(|r| multi_shared.rank(r).live.tx.is_none()));

    let mut by_rank: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    while let Some(batch) = timeout(MOCK_DEADLINE, multi_stream.next())
        .await
        .expect("EOF in time")
    {
        let batch = batch.expect("recovered multi-rank batch");
        by_rank
            .entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(
        by_rank,
        BTreeMap::from([(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 2, 3])])
    );
    assert_eq!(multi_shared.counts().subscribers_lagged, 2);
}

#[tokio::test]
async fn live_receivers_drop_deregisters_wakers_on_all_ranks() {
    let lab = start_rank_lab(4, 32).await;
    assert_eq!(lab.relay.shared.waker_counts(), vec![0, 0, 0, 0]);

    let s1 = lab.subscribe(0).expect("s1");
    let mut s2 = lab.subscribe(0).expect("s2");
    assert_eq!(lab.relay.shared.waker_counts(), vec![2, 2, 2, 2]);

    drop(s1);
    assert_eq!(lab.relay.shared.waker_counts(), vec![1, 1, 1, 1]);

    let mut parked = s2.next();
    assert!(futures::poll!(&mut parked).is_pending());
    emit_batch(&lab.relay, &synthetic_batch_for_rank(3, 0, 1));
    let first = timeout(Duration::from_secs(5), parked)
        .await
        .expect("s2 must wake via its surviving waker")
        .expect("stream open")
        .expect("batch");
    assert_eq!(first.dp_rank, Some(3));

    for r in 0..3 {
        let mut next = s2.next();
        assert!(futures::poll!(&mut next).is_pending());
        emit_batch(&lab.relay, &synthetic_batch_for_rank(r, 0, 1));
        let batch = timeout(Duration::from_secs(5), next)
            .await
            .expect("s2 must wake for each rank")
            .expect("stream open")
            .expect("batch");
        assert_eq!(batch.dp_rank, Some(r));
    }

    drop(s2);
    assert_eq!(lab.relay.shared.waker_counts(), vec![0, 0, 0, 0]);

    let single = start_rank_lab(1, 16).await;
    let s = single.subscribe(0).expect("1-rank sub");
    assert_eq!(single.relay.shared.waker_counts(), vec![1]);
    drop(s);
    assert_eq!(single.relay.shared.waker_counts(), vec![0]);
}

#[tokio::test]
async fn multi_rank_recv_wait_after_is_cancel_safe() {
    let lab = start_rank_lab(4, 32).await;
    let mut rx = {
        let mut all = lab.relay.shared.lock_all();
        LiveReceivers::subscribe(&lab.relay.shared, &mut all)
    };

    {
        let mut parked = std::pin::pin!(rx.recv());
        assert!(futures::poll!(parked.as_mut()).is_pending());
        emit_batch(&lab.relay, &synthetic_batch_for_rank(2, 0, 1));
    }

    let Ok(Live::Batch(live)) = timeout(MOCK_DEADLINE, rx.recv())
        .await
        .expect("live batch after cancelled recv in time")
    else {
        panic!("expected live batch after cancelled recv");
    };
    let first = live.claim().expect("batch");
    assert_eq!((first.dp_rank, first.sequence_number), (Some(2), 0));

    let mut parked_again = std::pin::pin!(rx.recv());
    assert!(futures::poll!(parked_again.as_mut()).is_pending());
    emit_batch(&lab.relay, &synthetic_batch_for_rank(1, 0, 1));
    let Ok(Live::Batch(live)) = timeout(MOCK_DEADLINE, parked_again)
        .await
        .expect("subsequent parked recv must still wake")
    else {
        panic!("expected live batch after subsequent wake");
    };
    let second = live.claim().expect("batch");
    assert_eq!((second.dp_rank, second.sequence_number), (Some(1), 0));
}

#[tokio::test]
async fn all_ranks_state_counts_and_partial_rank_snapshot_merge_sorted() {
    let lab = start_rank_lab(3, 16).await;

    let mut overflow_batch = synthetic_batch_for_rank(0, 0, 1);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut overflow_batch.events[0].data {
        stored.blocks[0].token_ids = vec![7u32; 4_097];
        stored.blocks[0].block_size = 4_097;
    }
    lab.relay.preload([overflow_batch]);
    for seq in 1..=20 {
        lab.relay.preload([
            synthetic_batch_for_rank(0, seq, 2),
            synthetic_batch_for_rank(2, seq, 3),
        ]);
    }
    let clear_rank1 = common::KvEventBatch {
        sequence_number: 0,
        timestamp: 1.0,
        events: vec![common::KvCacheEvent {
            event_id: 99,
            data: Some(kv_cache_event::Data::Cleared(
                common::KvCacheCleared::default(),
            )),
        }],
        dp_rank: Some(1),
        snapshot: None,
        load: None,
    };
    let remove_known_rank0 = common::KvEventBatch {
        sequence_number: 21,
        timestamp: 1.0,
        events: vec![common::KvCacheEvent {
            event_id: 100,
            data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                block_hashes: vec![3],
                tier: Some(KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                ..Default::default()
            })),
        }],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
    };
    let remove_unknown_rank2 = common::KvEventBatch {
        sequence_number: 21,
        timestamp: 1.0,
        events: vec![common::KvCacheEvent {
            event_id: 101,
            data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                block_hashes: vec![999_999],
                tier: Some(KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                ..Default::default()
            })),
        }],
        dp_rank: Some(2),
        snapshot: None,
        load: None,
    };
    let capped_rank0 = common::KvEventBatch {
        sequence_number: 22,
        timestamp: 1.0,
        events: vec![common::KvCacheEvent {
            event_id: 102,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                blocks: (0..=crate::kv_state::COPIES_CAP)
                    .map(|_| common::KvBlock {
                        block_hash: 777_777,
                        token_ids: vec![1, 2, 3, 4],
                        block_size: 4,
                        ..Default::default()
                    })
                    .collect(),
                tier: Some(KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                ..Default::default()
            })),
        }],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
    };
    lab.relay.preload([
        clear_rank1,
        remove_known_rank0,
        remove_unknown_rank2,
        capped_rank0,
    ]);

    {
        let mut all = lab.relay.shared.lock_all();
        let sc = all.state_counts();
        let base_stored = 1 + 20 * 2 + 20 * 3;
        assert_eq!(
            sc.stored,
            base_stored + u64::from(crate::kv_state::COPIES_CAP) + 1
        );
        assert_eq!(sc.removed, 1);
        assert_eq!(sc.cleared, 1);
        assert_eq!(sc.removed_unknown, 1);
        assert_eq!(sc.capped, 1);
        assert_eq!(sc.token_overflow, 1);
        assert_eq!(
            all.ranks.iter().map(|r| r.state.blocks()).sum::<u64>(),
            sc.stored - 1 - sc.capped
        );
        assert_eq!(
            all.ranks.iter().map(|r| r.state.entries()).sum::<usize>(),
            base_stored as usize
        );
        let copies = all.begin_snapshots();
        assert_eq!(
            copies.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 2]
        );
        for (i, copy) in copies {
            let _ = all.ranks[i].state.abandon_snapshot(&copy);
        }
    }

    let mut stream = lab.subscribe(0).expect("snapshot");
    let mut populated_ranks = Vec::new();
    let mut empty_ranks = Vec::new();
    loop {
        let batch = read(&mut stream).await;
        let marker = batch.snapshot.expect("snapshot chunk");
        let rank = batch.dp_rank.expect("dp_rank");
        if batch.events.is_empty() {
            empty_ranks.push(rank);
        } else {
            populated_ranks.push(rank);
        }
        if marker.index + 1 == marker.count {
            break;
        }
    }
    assert!(
        populated_ranks.windows(2).all(|w| w[0] <= w[1]),
        "{populated_ranks:?}"
    );
    assert_eq!(
        populated_ranks.iter().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 2])
    );
    assert_eq!(empty_ranks, vec![1]);
    assert_eq!(lab.relay.shared.copies_in_flight(), 0);
}

#[tokio::test]
async fn single_rank_lag_recovery_preserves_unaffected_rank_receivers() {
    let small = synthetic_batch_for_rank(0, 0, 1);
    let large = synthetic_batch_for_rank(1, 0, 32);
    let history_bytes = prost::Message::encoded_len(&large) + 256;
    assert!(5 * (prost::Message::encoded_len(&small) + 96) <= history_bytes);
    assert!(2 * (prost::Message::encoded_len(&large) + 96) > history_bytes);

    let mut publishers = Vec::new();
    let mut sources = Vec::new();
    for rank in 0..2 {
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
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(8));
    let relay = KvEventRelay::new(RelayConfig {
        sources,
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: DEFAULT_LOAD_TICK,
        heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
    });
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    relay.start();

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    for seq in 0..5 {
        emit_batch(&relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 0..2 {
        emit_batch(&relay, &synthetic_batch_for_rank(1, seq, 32));
    }
    assert!(relay.shared.rank(0).history.complete_from_start());
    assert_eq!(relay.shared.rank(1).history.oldest(), Some(1));

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..5 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen.get(&0), Some(&vec![0, 1, 2]));
    assert_eq!(seen.get(&1), Some(&vec![0, 1]));
    assert_eq!(relay.counts().subscribers_lagged, 1);

    emit_batch(&relay, &synthetic_batch_for_rank(0, 5, 1));
    emit_batch(&relay, &synthetic_batch_for_rank(1, 2, 32));
    for _ in 0..4 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }

    assert_eq!(seen[&0], vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(seen[&1], vec![0, 1, 2]);
    assert_eq!(relay.counts().subscribers_lagged, 1);
    drop(publishers);
}

#[tokio::test]
async fn shutdown_preserves_in_flight_restart_until_publisher_task_exits() {
    let lab = start_rank_lab(2, 16).await;
    for r in 0..2 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(r, 0, 1));
    }
    let mut stream = lab.subscribe(0).expect("sub");
    for _ in 0..2 {
        let _ = read(&mut stream).await;
    }

    assert_eq!(lab.relay.shared.rank(0).live.refs, 2);
    lab.relay.shared.rank(0).live.refs += 1;
    let in_flight_guard = RankLiveGuard(Arc::clone(&lab.relay.shared), 0);
    let shared = Arc::clone(&lab.relay.shared);
    drop(lab.relay);

    timeout(MOCK_DEADLINE, async {
        while shared.rank(1).live.refs != 0 || shared.rank(0).live.refs != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("aborted publisher tasks drop their live guards in time");

    let generation = shared.restart_rank(0, Some(0));
    assert_eq!(generation, 1);
    drop(in_flight_guard);
    assert_eq!(shared.rank(0).live.refs, 0);

    assert_eq!(read_error(&mut stream).await.code(), tonic::Code::DataLoss);
    read_end(&mut stream).await;
}

fn relay_live_batch(relay: &KvEventRelay, index: usize, seq: u64, payload: &[u8]) {
    let mut rlg = Relaying {
        config: &relay.config,
        source: &relay.config.sources[index],
        index,
        shared: &relay.shared,
        normalizer: Normalizer::new(),
        progress: &relay.load_source,
        event_ids: (0, 0),
    };
    rlg.relay_live(seq, super::decode(payload, seq));
}

#[tokio::test]
async fn waking_with_inline_stream_drop_does_not_deadlock() {
    struct DropOnWake<T> {
        value: Mutex<Option<T>>,
        woke: AtomicBool,
    }

    impl<T: Send + 'static> std::task::Wake for DropOnWake<T> {
        fn wake(self: Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            drop(
                self.value
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take(),
            );
        }
    }

    let wake_probe = Arc::new(SubWake::default());
    wake_all(vec![Arc::clone(&wake_probe)]);
    assert!(wake_probe.0.load(Ordering::SeqCst));

    let lab = start_rank_lab(2, 16).await;

    let send_holder = Arc::new(DropOnWake {
        value: Mutex::new(None),
        woke: AtomicBool::new(false),
    });
    let send_waker = std::task::Waker::from(Arc::clone(&send_holder));
    let mut cx = std::task::Context::from_waker(&send_waker);
    let mut send_stream = lab.subscribe(0).expect("send sub");
    assert!(futures::Stream::poll_next(send_stream.as_mut(), &mut cx).is_pending());
    *send_holder
        .value
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(send_stream);
    relay_live_batch(&lab.relay, 0, 0, &store_payload(1.0, &[1], None));
    assert!(send_holder.woke.load(Ordering::SeqCst));
    assert_eq!(lab.relay.shared.waker_counts(), vec![0, 0]);

    let restart_holder = Arc::new(DropOnWake {
        value: Mutex::new(None),
        woke: AtomicBool::new(false),
    });
    let restart_waker = std::task::Waker::from(Arc::clone(&restart_holder));
    let mut cx = std::task::Context::from_waker(&restart_waker);
    let mut restart_stream = lab.subscribe(0).expect("restart sub");
    let _ = read(&mut restart_stream).await;
    assert!(futures::Stream::poll_next(restart_stream.as_mut(), &mut cx).is_pending());
    *restart_holder
        .value
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(restart_stream);
    let _ = lab.relay.shared.restart_rank(1, Some(1));
    assert!(restart_holder.woke.load(Ordering::SeqCst));
    assert_eq!(lab.relay.shared.waker_counts(), vec![0, 0]);

    let guard_holder = Arc::new(DropOnWake {
        value: Mutex::new(None),
        woke: AtomicBool::new(false),
    });
    let guard_waker = std::task::Waker::from(Arc::clone(&guard_holder));
    let mut cx = std::task::Context::from_waker(&guard_waker);
    let mut guard_stream = lab.subscribe(0).expect("guard sub");
    let _ = read(&mut guard_stream).await;
    assert!(futures::Stream::poll_next(guard_stream.as_mut(), &mut cx).is_pending());
    *guard_holder
        .value
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(guard_stream);
    let shared = Arc::clone(&lab.relay.shared);
    drop(lab.relay);
    timeout(MOCK_DEADLINE, async {
        while !guard_holder.woke.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("inline-drop waker fires on publisher task exit");
    assert_eq!(shared.waker_counts(), vec![0, 0]);

    let unstarted = rank_lab(
        2,
        16,
        [
            DEFAULT_LOAD_TICK,
            DEFAULT_HEARTBEAT_INTERVAL,
            DEFAULT_HEARTBEAT_BACKOFF,
        ],
    )
    .await;
    let close_shared = Arc::clone(&unstarted.relay.shared);
    let mut rx = {
        let mut all = close_shared.lock_all();
        LiveReceivers::subscribe(&close_shared, &mut all)
    };
    let close_holder = Arc::new(DropOnWake {
        value: Mutex::new(None),
        woke: AtomicBool::new(false),
    });
    let close_waker = std::task::Waker::from(Arc::clone(&close_holder));
    let mut cx = std::task::Context::from_waker(&close_waker);
    let mut fut = Box::pin(async move { rx.recv().await });
    assert!(std::future::Future::poll(fut.as_mut(), &mut cx).is_pending());
    *close_holder
        .value
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(fut);
    drop(unstarted.relay);
    assert!(close_holder.woke.load(Ordering::SeqCst));
    assert_eq!(close_shared.waker_counts(), vec![0, 0]);
}

#[test]
fn per_rank_live_capacity_rounds_down_to_power_of_two_within_budget() {
    let _empty = RelayCore::new(0, 16, 1 << 20, LIVE_CHANNEL);

    for ranks in 1..=8 {
        let expected_cap = 1usize << (LIVE_CHANNEL / ranks).max(2).ilog2();
        assert!(
            ranks * expected_cap <= LIVE_CHANNEL,
            "ranks={ranks} cap={expected_cap} exceeds LIVE_CHANNEL={LIVE_CHANNEL}"
        );
        if ranks == 3 {
            assert_eq!(expected_cap, 1_024);
        }
        let core = RelayCore::new(ranks, 16, 1 << 20, LIVE_CHANNEL);
        let mut rx_fit = core.rank(0).live.tx.as_ref().expect("rx_fit").subscribe();
        for _ in 0..expected_cap {
            let _ = core.rank(0).live.send(Live::Restart { generation: 0 });
        }
        assert!(matches!(
            rx_fit.try_recv(),
            Ok(Live::Restart { generation: 0 })
        ));
        drop(rx_fit);

        let mut rx_lag = core.rank(0).live.tx.as_ref().expect("rx_lag").subscribe();
        for _ in 0..=expected_cap {
            let _ = core.rank(0).live.send(Live::Restart { generation: 0 });
        }
        assert!(matches!(
            rx_lag.try_recv(),
            Err(broadcast::error::TryRecvError::Lagged(1))
        ));
    }

    let floor = RelayCore::new(4, 16, 1 << 20, 2);
    let mut rx = floor
        .rank(0)
        .live
        .tx
        .as_ref()
        .expect("floor rx")
        .subscribe();
    for _ in 0..2 {
        let _ = floor.rank(0).live.send(Live::Restart { generation: 0 });
    }
    assert!(matches!(rx.try_recv(), Ok(Live::Restart { generation: 0 })));
    let mut rx_lag = floor
        .rank(0)
        .live
        .tx
        .as_ref()
        .expect("floor lag")
        .subscribe();
    for _ in 0..3 {
        let _ = floor.rank(0).live.send(Live::Restart { generation: 0 });
    }
    assert!(matches!(
        rx_lag.try_recv(),
        Err(broadcast::error::TryRecvError::Lagged(1))
    ));
}

#[test]
fn try_poll_all_round_robin_advances_and_wraps_next_rank() {
    let core = Arc::new(RelayCore::new(2, 16, 1 << 20, 4));
    let mut rx = {
        let mut all = core.lock_all();
        LiveReceivers::subscribe(&core, &mut all)
    };

    let _ = core.rank(0).live.send(Live::Restart { generation: 1 });
    let _ = core.rank(1).live.send(Live::Restart { generation: 2 });

    assert!(matches!(
        rx.poll_all(),
        Some(Ok(Live::Restart { generation: 1 }))
    ));
    assert_eq!((rx.1[0], rx.1[1]), (1, 0));
    assert!(matches!(
        rx.poll_all(),
        Some(Ok(Live::Restart { generation: 2 }))
    ));
    assert_eq!((rx.1[0], rx.1[1]), (0, 0));

    rx.0[0]
        .1
        .push_back(Live::Refill(EncodedBatch::new(&synthetic_batch_for_rank(
            0, 0, 1,
        ))));
    rx.0[1]
        .1
        .push_back(Live::Refill(EncodedBatch::new(&synthetic_batch_for_rank(
            1, 0, 1,
        ))));
    assert!(matches!(rx.poll_all(), Some(Ok(Live::Refill(_)))));
    assert_eq!((rx.1[0], rx.1[1]), (1, 0));
    assert!(matches!(rx.poll_all(), Some(Ok(Live::Refill(_)))));
    assert_eq!((rx.1[0], rx.1[1]), (0, 0));

    for g in 3..=5 {
        let _ = core.rank(1).live.send(Live::Restart { generation: g });
    }
    rx.1[0] = 1;
    assert!(matches!(rx.poll_all(), Some(Err(Some((1, 1))))));
    assert_eq!((rx.1[0], rx.1[1]), (1, 0));

    let live_queued = |r: &LiveReceivers| {
        r.0.iter()
            .flat_map(|s| &s.1)
            .filter(|i| !matches!(i, Live::Refill(_)))
            .count() as u64
    };
    let _ = core.rank(0).live.send(Live::Restart { generation: 6 });
    for g in 7..=9 {
        let _ = core.rank(1).live.send(Live::Restart { generation: g });
    }
    rx.1[0] = 0;
    assert!(matches!(rx.poll_all(), Some(Err(Some((1, 3))))));
    assert_eq!((rx.1[0], rx.1[1]), (0, 1));
    assert_eq!(live_queued(&rx), 1);
    assert!(matches!(
        rx.poll_all(),
        Some(Ok(Live::Restart { generation: 6 }))
    ));
    assert_eq!((rx.1[0], rx.1[1]), (1, 1));
    assert_eq!(live_queued(&rx), 1);
    assert!(matches!(
        rx.poll_all(),
        Some(Ok(Live::Restart { generation: 8 }))
    ));
    assert_eq!((rx.1[0], rx.1[1]), (0, 0));
    assert_eq!(live_queued(&rx), 0);

    rx.0[0]
        .1
        .push_back(Live::Refill(EncodedBatch::new(&synthetic_batch_for_rank(
            0, 1, 1,
        ))));
    for g in 10..=12 {
        let _ = core.rank(1).live.send(Live::Restart { generation: g });
    }
    rx.1[0] = 0;
    assert!(matches!(rx.poll_all(), Some(Err(Some((1, 2))))));
    assert_eq!((rx.1[0], rx.1[1]), (0, 0));
    assert_eq!(live_queued(&rx), 0);
    assert!(matches!(rx.poll_all(), Some(Ok(Live::Refill(_)))));
    assert_eq!((rx.1[0], rx.1[1]), (1, 1));
    assert_eq!(live_queued(&rx), 1);
    assert!(matches!(
        rx.poll_all(),
        Some(Ok(Live::Restart { generation: 11 }))
    ));
    assert_eq!((rx.1[0], rx.1[1]), (0, 0));
    assert_eq!(live_queued(&rx), 0);
}

#[tokio::test]
async fn single_rank_restart_with_inline_relay_drop_does_not_deadlock() {
    struct DropOnWake<T> {
        value: Mutex<Option<T>>,
        woke: AtomicBool,
    }

    impl<T: Send + 'static> std::task::Wake for DropOnWake<T> {
        fn wake(self: Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            drop(
                self.value
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take(),
            );
        }
    }

    let lab = start_rank_lab(1, 16).await;
    let send_holder = Arc::new(DropOnWake {
        value: Mutex::new(None),
        woke: AtomicBool::new(false),
    });
    let send_waker = std::task::Waker::from(Arc::clone(&send_holder));
    let mut cx = std::task::Context::from_waker(&send_waker);
    let mut send_stream = lab.subscribe(0).expect("1-rank send sub");
    assert!(futures::Stream::poll_next(send_stream.as_mut(), &mut cx).is_pending());
    *send_holder
        .value
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(send_stream);
    relay_live_batch(&lab.relay, 0, 0, &store_payload(1.0, &[1], None));
    assert!(send_holder.woke.load(Ordering::SeqCst));
    assert_eq!(lab.relay.shared.waker_counts(), vec![0]);

    let restart_holder = Arc::new(DropOnWake {
        value: Mutex::new(None),
        woke: AtomicBool::new(false),
    });
    let restart_waker = std::task::Waker::from(Arc::clone(&restart_holder));
    let mut cx = std::task::Context::from_waker(&restart_waker);
    let mut restart_stream = lab.subscribe(0).expect("1-rank restart sub");
    let _ = read(&mut restart_stream).await;
    assert!(futures::Stream::poll_next(restart_stream.as_mut(), &mut cx).is_pending());

    let shared = Arc::clone(&lab.relay.shared);
    assert_eq!(Arc::strong_count(&lab.relay), 1);
    let RankLab { publishers, relay } = lab;
    *restart_holder
        .value
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some((restart_stream, relay));

    let generation = shared.restart_rank(0, Some(0));
    assert_eq!(generation, 1);
    assert!(restart_holder.woke.load(Ordering::SeqCst));
    assert_eq!(shared.waker_counts(), vec![0]);
    drop(publishers);
}

#[tokio::test]
async fn lag_recovery_captures_all_already_lagged_ranks_before_yielding() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let lab = start_rank_lab(2, 3).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut stream = lab.subscribe(0).expect("sub");
    for seq in 0..=2 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(0, seq, 1));
        emit_batch(&lab.relay, &synthetic_batch_for_rank(1, seq, 1));
    }

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    let first = read(&mut stream).await;
    let first_rank = first.dp_rank.expect("dp_rank");
    seen.entry(first_rank)
        .or_default()
        .push(first.sequence_number);
    assert_eq!(lab.relay.counts().subscribers_lagged, 2);

    let unread_rank = 1 - first_rank;
    emit_batch(&lab.relay, &synthetic_batch_for_rank(unread_rank, 3, 1));
    assert_eq!(
        lab.relay.shared.rank(unread_rank as usize).history.oldest(),
        Some(1)
    );

    for _ in 0..6 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen[&first_rank], vec![0, 1, 2]);
    assert_eq!(seen[&unread_rank], vec![0, 1, 2, 3]);
    assert_eq!(lab.relay.counts().subscribers_lagged, 2);

    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let boundary = start_rank_lab(2, 3).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut s2 = boundary.subscribe(0).expect("boundary sub");
    for seq in 0..=2 {
        emit_batch(&boundary.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 0..=1 {
        emit_batch(&boundary.relay, &synthetic_batch_for_rank(1, seq, 1));
    }

    let mut boundary_seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..5 {
        let batch = read(&mut s2).await;
        boundary_seen
            .entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(boundary_seen[&0], vec![0, 1, 2]);
    assert_eq!(boundary_seen[&1], vec![0, 1]);
    assert_eq!(boundary.relay.counts().subscribers_lagged, 1);
}

#[tokio::test]
async fn latched_relay_failure_takes_precedence_over_later_rank_restart() {
    let lab = start_rank_lab(2, 16).await;
    let mut stream = lab.subscribe(0).expect("sub");

    {
        let mut global = lab.relay.shared.global();
        let record = lab.relay.shared.rank(1);
        let error = "rank 1 connect failed".to_string();
        global.failed = Some(error.clone());
        let wakes = record.live.send(Live::Failed(error));
        drop((record, global));
        wake_all(wakes);
    }

    let generation = lab.relay.shared.restart_rank(0, Some(0));
    assert_eq!(generation, 1);

    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    assert!(
        status.message().contains("rank 1 connect failed"),
        "{status}"
    );
    read_end(&mut stream).await;
}

#[tokio::test]
async fn restart_marker_reaches_every_rank_ahead_of_later_sequence_gap() {
    let lab = start_rank_lab(2, 16).await;
    emit_batch(&lab.relay, &synthetic_batch_for_rank(0, 0, 1));
    emit_batch(&lab.relay, &synthetic_batch_for_rank(1, 0, 1));
    emit_batch(&lab.relay, &synthetic_batch_for_rank(1, 1, 1));

    let mut stream = lab.subscribe(0).expect("sub");
    assert_eq!(
        tagged(&mut stream, 3).await,
        vec![(Some(0), 0), (Some(1), 0), (Some(1), 1)]
    );

    assert_eq!(lab.relay.shared.restart_rank(1, Some(1)), 1);
    emit_batch(&lab.relay, &synthetic_batch_for_rank(0, 2, 1));
    assert_eq!(lab.relay.shared.restart_rank(0, Some(0)), 2);
    let mut replacement = synthetic_batch_for_rank(0, 0, 1);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut replacement.events[0].data {
        stored.blocks[0].block_hash = 99_999;
    }
    emit_batch(&lab.relay, &replacement);

    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(status.message().contains("incarnation 1"), "{status}");
    read_end(&mut stream).await;

    let sym = start_rank_lab(2, 16).await;
    let mut sym_stream = sym.subscribe(0).expect("sym sub");
    emit_batch(&sym.relay, &synthetic_batch_for_rank(0, 0, 1));
    assert_eq!(tagged(&mut sym_stream, 1).await, vec![(Some(0), 0)]);
    assert_eq!(sym.relay.shared.restart_rank(0, Some(0)), 1);
    emit_batch(&sym.relay, &synthetic_batch_for_rank(1, 2, 1));
    let sym_status = read_error(&mut sym_stream).await;
    assert_eq!(sym_status.code(), tonic::Code::DataLoss);
    assert!(
        sym_status.message().contains("incarnation 1"),
        "{sym_status}"
    );
    read_end(&mut sym_stream).await;
}

#[tokio::test]
async fn refilling_lagged_rank_interleaves_with_healthy_rank_live_reads() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(8));
    let lab = start_rank_lab(2, 5).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut stream = lab.subscribe(0).expect("sub");
    for seq in 0..=4 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 0..=1 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(1, seq, 1));
    }

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for next_seq in 2..=5 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
        emit_batch(&lab.relay, &synthetic_batch_for_rank(1, next_seq, 1));
    }
    for _ in 0..7 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }

    assert_eq!(seen[&0], vec![0, 1, 2, 3, 4]);
    assert_eq!(seen[&1], vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);

    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let chained = start_rank_lab(2, 5).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    let mut s2 = chained.subscribe(0).expect("chained sub");
    for seq in 0..=2 {
        emit_batch(&chained.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    emit_batch(&chained.relay, &synthetic_batch_for_rank(1, 0, 1));
    let mut seen2: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..2 {
        let batch = read(&mut s2).await;
        seen2
            .entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen2[&0], vec![0]);
    assert_eq!(seen2[&1], vec![0]);

    for seq in 3..=5 {
        emit_batch(&chained.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 1..=3 {
        emit_batch(&chained.relay, &synthetic_batch_for_rank(1, seq, 1));
    }
    assert_eq!(chained.relay.shared.rank(0).history.oldest(), Some(1));
    for _ in 0..8 {
        let batch = read(&mut s2).await;
        seen2
            .entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen2[&0], vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(seen2[&1], vec![0, 1, 2, 3]);
    assert_eq!(chained.relay.counts().subscribers_lagged, 3);
}

#[tokio::test]
async fn secondary_lagged_rank_beyond_history_reports_its_rank_and_skipped() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let lab = start_rank_lab(2, 3).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut stream = lab.subscribe(0).expect("sub");
    for seq in 0..=2 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(0, seq, 1));
        emit_batch(&lab.relay, &synthetic_batch_for_rank(1, seq, 1));
    }
    emit_batch(&lab.relay, &synthetic_batch_for_rank(1, 3, 1));

    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(
        status.message().contains("fell 2 batches behind on rank 1"),
        "{status}"
    );
    assert!(
        status.message().contains("history no longer reaches back"),
        "{status}"
    );
    assert_eq!(lab.relay.counts().subscribers_lagged, 2);
    read_end(&mut stream).await;
}

#[tokio::test]
async fn closed_channel_resubscribe_clears_only_unread_lag() {
    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-closed-lag", None, "kv", 2);
    cfg.history_batches = 8;
    let relay = KvEventRelay::new_with_capacity(cfg, 4);
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    for seq in 0..=3 {
        emit_batch(&relay, &synthetic_batch_for_rank(0, seq, 1));
        emit_batch(&relay, &synthetic_batch_for_rank(1, seq, 1));
    }
    let shared = Arc::clone(&relay.shared);
    drop(relay);

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..8 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen[&0], vec![0, 1, 2, 3]);
    assert_eq!(seen[&1], vec![0, 1, 2, 3]);
    assert_eq!(shared.counts().subscribers_lagged, 2);
    read_end(&mut stream).await;
}

#[test]
#[should_panic(expected = "capacity")]
fn new_with_capacity_rejects_zero() {
    let cfg = RelayConfig::for_publisher("ipc:///tmp/unused", None, "kv", 1);
    let _ = KvEventRelay::new_with_capacity(cfg, 0);
}

#[tokio::test]
async fn healthy_rank_poll_captures_other_ranks_lag_before_yielding() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let lab = start_rank_lab(2, 3).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut stream = lab.subscribe(0).expect("sub");
    for seq in 0..=2 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(1, seq, 1));
    }
    emit_batch(&lab.relay, &synthetic_batch_for_rank(0, 0, 1));

    let first = read(&mut stream).await;
    assert_eq!((first.dp_rank, first.sequence_number), (Some(0), 0));
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);

    emit_batch(&lab.relay, &synthetic_batch_for_rank(1, 3, 1));
    assert_eq!(lab.relay.shared.rank(1).history.oldest(), Some(1));

    let mut rank1 = Vec::new();
    for _ in 0..4 {
        let batch = read(&mut stream).await;
        assert_eq!(batch.dp_rank, Some(1));
        rank1.push(batch.sequence_number);
    }
    assert_eq!(rank1, vec![0, 1, 2, 3]);
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
}

#[tokio::test]
async fn chained_lag_refill_overflows_batch_cap_with_data_loss() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let lab = start_rank_lab(2, 6).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    let mut stream = lab.subscribe(0).expect("sub");
    for seq in 0..3 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 0..6 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(1, seq, 1));
    }

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..7 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen[&0], vec![0, 1, 2]);
    assert_eq!(seen[&1], vec![0, 1, 2, 3]);

    for seq in 3..6 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 6..12 {
        emit_batch(&lab.relay, &synthetic_batch_for_rank(1, seq, 1));
    }
    assert_eq!(lab.relay.shared.rank(1).history.oldest(), Some(6));

    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(
        status.message().contains("fell 4 batches behind on rank 1"),
        "{status}"
    );
    assert!(
        status
            .message()
            .contains("refill queue hit the history limit"),
        "{status}"
    );
    assert!(
        !status.message().contains("history no longer reaches back"),
        "{status}"
    );
    read_end(&mut stream).await;
}

#[tokio::test]
async fn chained_lag_refill_overflows_byte_cap_with_data_loss() {
    let sample = synthetic_batch_for_rank(1, 1, 16);
    let entry_bytes = prost::Message::encoded_len(&sample) + 96;
    let history_bytes = 3 * entry_bytes;
    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-bytes", None, "kv", 2);
    cfg.history_batches = 10;
    cfg.history_bytes = history_bytes;
    let relay = KvEventRelay::new_with_capacity(cfg, 4);

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");
    emit_batch(&relay, &synthetic_batch_for_rank(1, 0, 1));
    let zero = read(&mut stream).await;
    assert_eq!((zero.dp_rank, zero.sequence_number), (Some(1), 0));

    for seq in 1..=3 {
        let batch = synthetic_batch_for_rank(1, seq, 16);
        assert_eq!(prost::Message::encoded_len(&batch) + 96, entry_bytes);
        emit_batch(&relay, &batch);
    }
    for seq in 0..=1 {
        emit_batch(&relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    assert_eq!(relay.shared.rank(1).history.oldest(), Some(1));

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..3 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen[&0], vec![0, 1]);
    assert_eq!(seen[&1], vec![1]);

    for seq in 4..=6 {
        let batch = synthetic_batch_for_rank(1, seq, 16);
        assert_eq!(prost::Message::encoded_len(&batch) + 96, entry_bytes);
        emit_batch(&relay, &batch);
    }
    assert_eq!(relay.shared.rank(1).history.oldest(), Some(4));

    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(
        status.message().contains("fell 1 batches behind on rank 1"),
        "{status}"
    );
    assert!(
        status
            .message()
            .contains("refill queue hit the history limit"),
        "{status}"
    );
    assert!(
        !status.message().contains("history no longer reaches back"),
        "{status}"
    );
    read_end(&mut stream).await;
}

#[tokio::test]
async fn repeated_rank0_lag_preserves_round_robin_across_all_ranks_without_data_loss() {
    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-rr", None, "kv", 4);
    cfg.history_batches = 12;
    let relay = KvEventRelay::new_with_capacity(cfg, 8);
    assert_eq!(relay.shared.live_cap, 2);

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    let mut order = Vec::new();
    let mut r0_seq = 0u64;
    for round in 0..5u64 {
        for _ in 0..3 {
            emit_batch(&relay, &synthetic_batch_for_rank(0, r0_seq, 1));
            r0_seq += 1;
        }
        for rank in 1..4 {
            emit_batch(&relay, &synthetic_batch_for_rank(rank, round, 1));
        }
        for _ in 0..3 {
            let batch = read(&mut stream).await;
            let rank = batch.dp_rank.expect("dp_rank");
            order.push(rank);
            seen.entry(rank).or_default().push(batch.sequence_number);
        }
    }
    assert_eq!(order, vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2]);
    for _ in 0..15 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(relay.counts().subscribers_lagged, 5);

    for rank in 1..4 {
        emit_batch(&relay, &synthetic_batch_for_rank(rank, 5, 1));
    }
    let mut per_lag_order = Vec::new();
    for step in 0..4u64 {
        for _ in 0..3 {
            emit_batch(&relay, &synthetic_batch_for_rank(0, r0_seq, 1));
            r0_seq += 1;
        }
        if step > 0 {
            emit_batch(&relay, &synthetic_batch_for_rank(1, 5 + step, 1));
        }
        let batch = read(&mut stream).await;
        let rank = batch.dp_rank.expect("dp_rank");
        per_lag_order.push(rank);
        seen.entry(rank).or_default().push(batch.sequence_number);
    }
    assert_eq!(per_lag_order, vec![1, 2, 3, 0]);
    for _ in 0..14 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen[&0], (0..27).collect::<Vec<_>>());
    assert_eq!(seen[&1], (0..9).collect::<Vec<_>>());
    assert_eq!(seen[&2], (0..6).collect::<Vec<_>>());
    assert_eq!(seen[&3], (0..6).collect::<Vec<_>>());
}

#[tokio::test]
async fn prefetch_preserves_full_healthy_rank_during_lagged_refill_and_stays_bounded() {
    let small = synthetic_batch_for_rank(0, 0, 1);
    let large = synthetic_batch_for_rank(1, 0, 32);
    let history_bytes = prost::Message::encoded_len(&large) + 256;
    assert!(5 * (prost::Message::encoded_len(&small) + 96) <= history_bytes);
    assert!(2 * (prost::Message::encoded_len(&large) + 96) > history_bytes);

    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-prefetch", None, "kv", 2);
    cfg.history_batches = 16;
    cfg.history_bytes = history_bytes;
    let relay = KvEventRelay::new_with_capacity(cfg, 8);
    assert_eq!(relay.shared.live_cap, 4);

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    for seq in 0..=4 {
        emit_batch(&relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 0..=2 {
        emit_batch(&relay, &synthetic_batch_for_rank(1, seq, 32));
    }

    let mut order = Vec::new();
    let mut seen: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for next_seq in 3..=5 {
        let batch = read(&mut stream).await;
        let rank = batch.dp_rank.expect("dp_rank");
        order.push(rank);
        seen.entry(rank).or_default().push(batch.sequence_number);
        emit_batch(&relay, &synthetic_batch_for_rank(1, next_seq, 32));
    }
    assert_eq!(order, vec![0, 1, 0]);
    assert_eq!(relay.shared.rank(1).history.oldest(), Some(5));

    for _ in 0..8 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen[&0], vec![0, 1, 2, 3, 4]);
    assert_eq!(seen[&1], vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(relay.counts().subscribers_lagged, 1);

    for seq in 5..=9 {
        emit_batch(&relay, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 6..=8 {
        emit_batch(&relay, &synthetic_batch_for_rank(1, seq, 32));
    }
    for next_seq in 9..=18 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
        emit_batch(&relay, &synthetic_batch_for_rank(1, next_seq, 32));
    }
    for _ in 0..8 {
        let batch = read(&mut stream).await;
        seen.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen[&0], (0..=9).collect::<Vec<_>>());
    assert_eq!(seen[&1], (0..=18).collect::<Vec<_>>());

    let mut cfg_bound =
        RelayConfig::for_publisher("ipc:///tmp/unused-prefetch-bound", None, "kv", 2);
    cfg_bound.history_batches = 16;
    cfg_bound.history_bytes = history_bytes;
    let relay_bound = KvEventRelay::new_with_capacity(cfg_bound, 8);
    for seq in 0..=4 {
        relay_bound.preload([synthetic_batch_for_rank(0, seq, 1)]);
    }
    let mut s_bound = relay_bound
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("bound sub");
    for seq in 0..=3 {
        emit_batch(&relay_bound, &synthetic_batch_for_rank(1, seq, 32));
    }
    for step in 0..4u64 {
        let b = read(&mut s_bound).await;
        assert_eq!((b.dp_rank, b.sequence_number), (Some(0), step));
        emit_batch(&relay_bound, &synthetic_batch_for_rank(1, 4 + step, 32));
    }
    let b4 = read(&mut s_bound).await;
    assert_eq!((b4.dp_rank, b4.sequence_number), (Some(0), 4));
    assert_eq!(relay_bound.counts().subscribers_lagged, 0);
    emit_batch(&relay_bound, &synthetic_batch_for_rank(1, 8, 32));
    let status = read_error(&mut s_bound).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(
        status.message().contains("fell 1 batches behind on rank 1"),
        "{status}"
    );
    assert!(
        status.message().contains("history no longer reaches back"),
        "{status}"
    );
    read_end(&mut s_bound).await;

    let mut cfg2 = RelayConfig::for_publisher("ipc:///tmp/unused-prefetch-lag", None, "kv", 2);
    cfg2.history_batches = 4;
    let relay2 = KvEventRelay::new_with_capacity(cfg2, 4);
    let mut s2 = relay2
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub2");
    for seq in 0..=2 {
        emit_batch(&relay2, &synthetic_batch_for_rank(0, seq, 1));
    }
    for seq in 0..=1 {
        emit_batch(&relay2, &synthetic_batch_for_rank(1, seq, 1));
    }
    let first = read(&mut s2).await;
    assert_eq!((first.dp_rank, first.sequence_number), (Some(0), 0));
    for seq in 2..=4 {
        emit_batch(&relay2, &synthetic_batch_for_rank(1, seq, 1));
    }
    assert_eq!(relay2.shared.rank(1).history.oldest(), Some(1));
    let mut seen2: BTreeMap<i32, Vec<u64>> = BTreeMap::from([(0, vec![0])]);
    for _ in 0..7 {
        let batch = read(&mut s2).await;
        seen2
            .entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    assert_eq!(seen2[&0], vec![0, 1, 2]);
    assert_eq!(seen2[&1], vec![0, 1, 2, 3, 4]);
}

#[tokio::test]
async fn initial_replay_snapshot_and_due_capture_lagged_ranks_against_subscription_cut() {
    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-replay-cut", None, "kv", 2);
    cfg.history_batches = 3;
    let relay = KvEventRelay::new_with_capacity(cfg, 4);
    relay.preload([synthetic_batch_for_rank(0, 0, 1)]);

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");
    for seq in 0..=2 {
        emit_batch(&relay, &synthetic_batch_for_rank(1, seq, 1));
    }

    let first = read(&mut stream).await;
    assert_eq!((first.dp_rank, first.sequence_number), (Some(0), 0));
    assert_eq!(relay.counts().subscribers_lagged, 1);

    emit_batch(&relay, &synthetic_batch_for_rank(1, 3, 1));
    assert_eq!(relay.shared.rank(1).history.oldest(), Some(1));

    let mut rank1 = Vec::new();
    for _ in 0..4 {
        let batch = read(&mut stream).await;
        assert_eq!(batch.dp_rank, Some(1));
        rank1.push(batch.sequence_number);
    }
    assert_eq!(rank1, vec![0, 1, 2, 3]);
    assert_eq!(relay.counts().subscribers_lagged, 1);

    let mut cfg_self = RelayConfig::for_publisher("ipc:///tmp/unused-self-cut", None, "kv", 2);
    cfg_self.history_batches = 3;
    let relay_self = KvEventRelay::new_with_capacity(cfg_self, 4);
    relay_self.preload([
        synthetic_batch_for_rank(0, 0, 1),
        synthetic_batch_for_rank(0, 1, 1),
    ]);
    let mut s_self = relay_self
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("self sub");
    for seq in 2..=4 {
        emit_batch(&relay_self, &synthetic_batch_for_rank(0, seq, 1));
    }
    assert_eq!(relay_self.shared.rank(0).history.oldest(), Some(2));
    let b0 = read(&mut s_self).await;
    assert_eq!((b0.dp_rank, b0.sequence_number), (Some(0), 0));
    assert_eq!(relay_self.counts().subscribers_lagged, 1);
    emit_batch(&relay_self, &synthetic_batch_for_rank(0, 5, 1));
    assert_eq!(relay_self.shared.rank(0).history.oldest(), Some(3));
    let mut seqs = vec![0];
    for _ in 0..5 {
        let b = read(&mut s_self).await;
        assert_eq!(b.dp_rank, Some(0));
        seqs.push(b.sequence_number);
    }
    assert_eq!(seqs, vec![0, 1, 2, 3, 4, 5]);

    let mut cfg_snap = RelayConfig::for_publisher("ipc:///tmp/unused-snap-cut", None, "kv", 2);
    cfg_snap.history_batches = 3;
    let relay_snap = KvEventRelay::new_with_capacity(cfg_snap, 4);
    for seq in 0..=4 {
        relay_snap.preload([synthetic_batch_for_rank(0, seq, 1)]);
    }
    let mut s_snap = relay_snap
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("snap sub");
    for seq in 0..=2 {
        emit_batch(&relay_snap, &synthetic_batch_for_rank(1, seq, 1));
    }
    let chunk0 = read(&mut s_snap).await;
    let mut marker = chunk0.snapshot.expect("snapshot chunk 0");
    assert_eq!(relay_snap.counts().subscribers_lagged, 1);
    emit_batch(&relay_snap, &synthetic_batch_for_rank(1, 3, 1));
    assert_eq!(relay_snap.shared.rank(1).history.oldest(), Some(1));
    while marker.index + 1 < marker.count {
        marker = read(&mut s_snap).await.snapshot.expect("snapshot chunk");
    }
    let mut snap_rank1 = Vec::new();
    for _ in 0..4 {
        let batch = read(&mut s_snap).await;
        assert_eq!(batch.dp_rank, Some(1));
        snap_rank1.push(batch.sequence_number);
    }
    assert_eq!(snap_rank1, vec![0, 1, 2, 3]);
    assert_eq!(relay_snap.counts().subscribers_lagged, 1);

    struct StaticLoad;
    impl LoadSource for StaticLoad {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad::default())
        }
    }

    let mut cfg_due = RelayConfig::for_publisher("ipc:///tmp/unused-due-cut", None, "kv", 2);
    cfg_due.history_batches = 3;
    cfg_due.load_tick = Duration::from_millis(5);
    cfg_due.heartbeat_interval = Duration::from_secs(60);
    let relay_due = KvEventRelay::new_with_capacity(cfg_due, 4);
    relay_due.set_load_source(Arc::new(StaticLoad));
    let mut s_due = relay_due
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .expect("due sub");
    let beat0 = read(&mut s_due).await;
    assert!(load_only_marker(&beat0));
    for seq in 0..=2 {
        emit_batch(&relay_due, &synthetic_batch_for_rank(1, seq, 1));
    }
    let beat1 = read(&mut s_due).await;
    assert!(load_only_marker(&beat1));
    assert_eq!(relay_due.counts().subscribers_lagged, 1);
    emit_batch(&relay_due, &synthetic_batch_for_rank(1, 3, 1));
    assert_eq!(relay_due.shared.rank(1).history.oldest(), Some(1));
    let mut due_rank1 = Vec::new();
    while due_rank1.len() < 4 {
        let batch = read(&mut s_due).await;
        if !load_only_marker(&batch) {
            assert_eq!(batch.dp_rank, Some(1));
            due_rank1.push(batch.sequence_number);
        }
    }
    assert_eq!(due_rank1, vec![0, 1, 2, 3]);
    assert_eq!(relay_due.counts().subscribers_lagged, 1);

    let mut cfg_yield = RelayConfig::for_publisher("ipc:///tmp/unused-flush-yield", None, "kv", 2);
    cfg_yield.history_batches = 3;
    cfg_yield.load_tick = Duration::from_millis(5);
    cfg_yield.heartbeat_interval = Duration::from_secs(60);
    let relay_yield = KvEventRelay::new_with_capacity(cfg_yield, 4);
    relay_yield.set_load_source(Arc::new(StaticLoad));
    let mut s_yield = relay_yield
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .expect("yield sub");
    let beat0 = read(&mut s_yield).await;
    assert!(load_only_marker(&beat0));
    for seq in 0..=2 {
        emit_batch(&relay_yield, &synthetic_batch_for_rank(1, seq, 1));
    }
    let mut next_beat = std::pin::pin!(s_yield.next());
    assert!(futures::poll!(next_beat.as_mut()).is_pending());
    assert_eq!(relay_yield.counts().subscribers_lagged, 1);
    emit_batch(&relay_yield, &synthetic_batch_for_rank(1, 3, 1));
    assert_eq!(relay_yield.shared.rank(1).history.oldest(), Some(1));
    let beat1 = timeout(MOCK_DEADLINE, next_beat)
        .await
        .expect("second heartbeat in time")
        .expect("stream open")
        .expect("second heartbeat");
    assert!(load_only_marker(&beat1));
    let mut yield_rank1 = Vec::new();
    while yield_rank1.len() < 4 {
        let batch = read(&mut s_yield).await;
        if !load_only_marker(&batch) {
            assert_eq!(batch.dp_rank, Some(1));
            yield_rank1.push(batch.sequence_number);
        }
    }
    assert_eq!(yield_rank1, vec![0, 1, 2, 3]);
    assert_eq!(relay_yield.counts().subscribers_lagged, 1);

    let mut cfg_live_yield =
        RelayConfig::for_publisher("ipc:///tmp/unused-live-yield", None, "kv", 2);
    cfg_live_yield.history_batches = 3;
    cfg_live_yield.load_tick = Duration::from_secs(60);
    cfg_live_yield.heartbeat_interval = Duration::from_secs(60);
    let relay_live_yield = KvEventRelay::new_with_capacity(cfg_live_yield, 4);
    relay_live_yield.set_load_source(Arc::new(StaticLoad));
    let mut s_live_yield = relay_live_yield
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("live yield sub");
    emit_batch(&relay_live_yield, &synthetic_batch_for_rank(0, 0, 1));
    let b0 = read(&mut s_live_yield).await;
    assert!(b0.load.is_some());
    for seq in 0..=2 {
        emit_batch(&relay_live_yield, &synthetic_batch_for_rank(1, seq, 1));
    }
    let mut next_live = std::pin::pin!(s_live_yield.next());
    assert!(futures::poll!(next_live.as_mut()).is_pending());
    assert_eq!(relay_live_yield.counts().subscribers_lagged, 1);
    emit_batch(&relay_live_yield, &synthetic_batch_for_rank(1, 3, 1));
    assert_eq!(relay_live_yield.shared.rank(1).history.oldest(), Some(1));
    let first_r1 = timeout(MOCK_DEADLINE, next_live)
        .await
        .expect("first rank 1 batch in time")
        .expect("stream open")
        .expect("rank 1 batch");
    let mut live_yield_rank1 = vec![(first_r1.dp_rank, first_r1.sequence_number)];
    for _ in 0..3 {
        let batch = read(&mut s_live_yield).await;
        live_yield_rank1.push((batch.dp_rank, batch.sequence_number));
    }
    assert_eq!(
        live_yield_rank1,
        vec![(Some(1), 0), (Some(1), 1), (Some(1), 2), (Some(1), 3)]
    );
    assert_eq!(relay_live_yield.counts().subscribers_lagged, 1);
}

#[tokio::test]
async fn round_robin_forward_gap_after_rank_restart_returns_data_loss() {
    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-gap-live", None, "kv", 2);
    cfg.history_batches = 8;
    let relay = KvEventRelay::new_with_capacity(cfg, 8);
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    emit_batch(&relay, &synthetic_batch_for_rank(1, 0, 1));
    let b10 = read(&mut stream).await;
    assert_eq!((b10.dp_rank, b10.sequence_number), (Some(1), 0));
    emit_batch(&relay, &synthetic_batch_for_rank(0, 0, 1));
    let b00 = read(&mut stream).await;
    assert_eq!((b00.dp_rank, b00.sequence_number), (Some(0), 0));

    emit_batch(&relay, &synthetic_batch_for_rank(0, 1, 1));
    relay.shared.rank(1).history.push_lost(1);
    emit_batch(&relay, &synthetic_batch_for_rank(1, 2, 1));
    assert_eq!(relay.shared.restart_rank(1, Some(1)), 1);
    let mut replacement = synthetic_batch_for_rank(1, 0, 1);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut replacement.events[0].data {
        stored.blocks[0].block_hash = 777_777;
    }
    emit_batch(&relay, &replacement);

    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(status.message().contains("incarnation 1"), "{status}");
    read_end(&mut stream).await;

    let mut cfg_rf = RelayConfig::for_publisher("ipc:///tmp/unused-gap-refill", None, "kv", 2);
    cfg_rf.history_batches = 8;
    let relay_rf = KvEventRelay::new_with_capacity(cfg_rf, 4);
    let mut s_rf = relay_rf
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("refill sub");
    emit_batch(&relay_rf, &synthetic_batch_for_rank(1, 0, 1));
    let r10 = read(&mut s_rf).await;
    assert_eq!((r10.dp_rank, r10.sequence_number), (Some(1), 0));
    emit_batch(&relay_rf, &synthetic_batch_for_rank(0, 0, 1));
    relay_rf.shared.rank(1).history.push_lost(1);
    for seq in 2..=4 {
        emit_batch(&relay_rf, &synthetic_batch_for_rank(1, seq, 1));
    }
    let r00 = read(&mut s_rf).await;
    assert_eq!((r00.dp_rank, r00.sequence_number), (Some(0), 0));
    assert_eq!(relay_rf.counts().subscribers_lagged, 1);
    emit_batch(&relay_rf, &synthetic_batch_for_rank(0, 1, 1));
    assert_eq!(relay_rf.shared.restart_rank(1, Some(1)), 1);
    emit_batch(&relay_rf, &replacement);

    let rf_status = read_error(&mut s_rf).await;
    assert_eq!(rf_status.code(), tonic::Code::DataLoss);
    assert!(rf_status.message().contains("incarnation 1"), "{rf_status}");
    read_end(&mut s_rf).await;

    let mut cfg_ok = RelayConfig::for_publisher("ipc:///tmp/unused-gap-ok", None, "kv", 2);
    cfg_ok.history_batches = 8;
    let relay_ok = KvEventRelay::new_with_capacity(cfg_ok, 8);
    let mut s_ok = relay_ok
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("ok sub");
    emit_batch(&relay_ok, &synthetic_batch_for_rank(1, 0, 1));
    let _ = read(&mut s_ok).await;
    emit_batch(&relay_ok, &synthetic_batch_for_rank(0, 0, 1));
    let _ = read(&mut s_ok).await;
    emit_batch(&relay_ok, &synthetic_batch_for_rank(0, 1, 1));
    let b01 = read(&mut s_ok).await;
    assert_eq!((b01.dp_rank, b01.sequence_number), (Some(0), 1));
    relay_ok.shared.rank(1).history.push_lost(1);
    emit_batch(&relay_ok, &synthetic_batch_for_rank(1, 2, 1));
    let gap = read(&mut s_ok).await;
    assert_eq!((gap.dp_rank, gap.sequence_number), (Some(1), 2));

    let mut cfg_zero = RelayConfig::for_publisher("ipc:///tmp/unused-gap-zero", None, "kv", 2);
    cfg_zero.history_batches = 8;
    let relay_zero = KvEventRelay::new_with_capacity(cfg_zero, 8);
    let mut s_zero = relay_zero
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("zero sub");
    emit_batch(&relay_zero, &synthetic_batch_for_rank(1, 0, 1));
    let _ = read(&mut s_zero).await;
    emit_batch(&relay_zero, &synthetic_batch_for_rank(0, 0, 1));
    let _ = read(&mut s_zero).await;
    emit_batch(&relay_zero, &synthetic_batch_for_rank(0, 1, 1));
    relay_zero.shared.rank(1).history.push_lost(1);
    emit_batch(&relay_zero, &synthetic_batch_for_rank(1, 2, 1));
    assert_eq!(read_error(&mut s_zero).await.code(), tonic::Code::DataLoss);
    read_end(&mut s_zero).await;
    assert_eq!(relay_zero.shared.restart_rank(1, Some(1)), 1);
    emit_batch(&relay_zero, &replacement);
    let mut reconnected = relay_zero
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("reconnected sub");
    let mut recovered = Vec::new();
    for _ in 0..3 {
        let b = read(&mut reconnected).await;
        recovered.push((b.dp_rank, b.sequence_number, stored_hashes(&b)));
    }
    assert_eq!(recovered[2], (Some(1), 0, vec![(None, vec![777_777])]));

    let mut cfg_no_r0 = RelayConfig::for_publisher("ipc:///tmp/unused-gap-no-r0", None, "kv", 2);
    cfg_no_r0.history_batches = 8;
    let relay_no_r0 = KvEventRelay::new_with_capacity(cfg_no_r0, 8);
    let mut s_no_r0 = relay_no_r0
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("no-r0 sub");
    emit_batch(&relay_no_r0, &synthetic_batch_for_rank(1, 0, 1));
    let _ = read(&mut s_no_r0).await;
    relay_no_r0.shared.rank(1).history.push_lost(1);
    emit_batch(&relay_no_r0, &synthetic_batch_for_rank(1, 2, 1));
    assert_eq!(read_error(&mut s_no_r0).await.code(), tonic::Code::DataLoss);
    read_end(&mut s_no_r0).await;

    let mut cfg_first = RelayConfig::for_publisher("ipc:///tmp/unused-gap-first", None, "kv", 2);
    cfg_first.history_batches = 8;
    let relay_first = KvEventRelay::new_with_capacity(cfg_first, 8);
    let mut s_first = relay_first
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("first sub");
    emit_batch(&relay_first, &synthetic_batch_for_rank(0, 0, 1));
    let _ = read(&mut s_first).await;
    emit_batch(&relay_first, &synthetic_batch_for_rank(1, 2, 1));
    let first_r1 = read(&mut s_first).await;
    assert_eq!((first_r1.dp_rank, first_r1.sequence_number), (Some(1), 2));

    let mut cfg_zero_fail =
        RelayConfig::for_publisher("ipc:///tmp/unused-gap-zero-fail", None, "kv", 2);
    cfg_zero_fail.history_batches = 8;
    let relay_zero_fail = KvEventRelay::new_with_capacity(cfg_zero_fail, 8);
    let mut s_zero_fail = relay_zero_fail
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("zero fail sub");
    emit_batch(&relay_zero_fail, &synthetic_batch_for_rank(1, 0, 1));
    let _ = read(&mut s_zero_fail).await;
    emit_batch(&relay_zero_fail, &synthetic_batch_for_rank(0, 0, 1));
    let _ = read(&mut s_zero_fail).await;
    relay_zero_fail.shared.rank(1).history.push_lost(1);
    emit_batch(&relay_zero_fail, &synthetic_batch_for_rank(1, 2, 1));
    relay_zero_fail.shared.global().failed = Some("rank 1 down".to_string());
    let zf_status = read_error(&mut s_zero_fail).await;
    assert_eq!(zf_status.code(), tonic::Code::FailedPrecondition);
    assert!(zf_status.message().contains("rank 1 down"), "{zf_status}");
    read_end(&mut s_zero_fail).await;

    let mut cfg_wide = RelayConfig::for_publisher("ipc:///tmp/unused-gap-wide", None, "kv", 2);
    cfg_wide.history_batches = 8;
    let relay_wide = KvEventRelay::new_with_capacity(cfg_wide, 8);
    let mut s_wide = relay_wide
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("wide sub");
    emit_batch(&relay_wide, &synthetic_batch_for_rank(1, 0, 1));
    let _ = read(&mut s_wide).await;
    emit_batch(&relay_wide, &synthetic_batch_for_rank(0, 0, 1));
    let _ = read(&mut s_wide).await;
    relay_wide.shared.rank(1).history.push_lost_range(1, 2);
    emit_batch(&relay_wide, &synthetic_batch_for_rank(1, 3, 1));
    assert_eq!(relay_wide.shared.restart_rank(1, Some(1)), 1);
    assert_eq!(read_error(&mut s_wide).await.code(), tonic::Code::DataLoss);

    let mut cfg_contig =
        RelayConfig::for_publisher("ipc:///tmp/unused-gap-contiguous", None, "kv", 2);
    cfg_contig.history_batches = 8;
    let relay_contig = KvEventRelay::new_with_capacity(cfg_contig, 8);
    let mut s_contig = relay_contig
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("contig sub");
    emit_batch(&relay_contig, &synthetic_batch_for_rank(0, 0, 1));
    let _ = read(&mut s_contig).await;
    emit_batch(&relay_contig, &synthetic_batch_for_rank(1, 0, 1));
    let _ = read(&mut s_contig).await;
    emit_batch(&relay_contig, &synthetic_batch_for_rank(0, 1, 1));
    assert_eq!(relay_contig.shared.restart_rank(1, Some(1)), 1);
    let c01 = read(&mut s_contig).await;
    assert_eq!((c01.dp_rank, c01.sequence_number), (Some(0), 1));
    assert_eq!(
        read_error(&mut s_contig).await.code(),
        tonic::Code::DataLoss
    );

    let mut cfg_fail = RelayConfig::for_publisher("ipc:///tmp/unused-gap-fail", None, "kv", 2);
    cfg_fail.history_batches = 8;
    let relay_fail = KvEventRelay::new_with_capacity(cfg_fail, 8);
    let mut s_fail = relay_fail
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("fail sub");
    emit_batch(&relay_fail, &synthetic_batch_for_rank(1, 0, 1));
    let _ = read(&mut s_fail).await;
    emit_batch(&relay_fail, &synthetic_batch_for_rank(0, 0, 1));
    let _ = read(&mut s_fail).await;
    relay_fail.shared.rank(1).history.push_lost(1);
    emit_batch(&relay_fail, &synthetic_batch_for_rank(1, 2, 1));
    relay_fail.shared.global().failed = Some("rank 1 failed".to_string());
    assert_eq!(relay_fail.shared.restart_rank(1, Some(1)), 1);
    let fail_status = read_error(&mut s_fail).await;
    assert_eq!(fail_status.code(), tonic::Code::FailedPrecondition);
    assert!(
        fail_status.message().contains("rank 1 failed"),
        "{fail_status}"
    );
    read_end(&mut s_fail).await;
}

#[tokio::test]
async fn pending_snapshot_build_captures_lagged_live_batches_and_services_wakes() {
    struct CountWake(AtomicBool);
    impl std::task::Wake for CountWake {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let make_held = |name: &str| {
        let mut cfg = RelayConfig::for_publisher(name, None, "kv", 2);
        cfg.history_batches = 3;
        let relay = KvEventRelay::new_with_capacity(cfg, 4);
        assert_eq!(relay.shared.live_cap, 2);
        for seq in 0..=3 {
            relay.preload([
                synthetic_batch_for_rank(0, seq, 1),
                synthetic_batch_for_rank(1, seq, 1),
            ]);
        }
        let (done, build, pending) = {
            let mut shared = relay.shared.lock_all();
            let cuts = BTreeMap::from([
                (
                    Some(0),
                    RankCut {
                        through: 3,
                        unknown_before: 0,
                    },
                ),
                (
                    Some(1),
                    RankCut {
                        through: 3,
                        unknown_before: 0,
                    },
                ),
            ]);
            let (done, built) = watch::channel(None);
            let build = Arc::new(SnapshotBuild {
                cuts,
                generation: shared.generation,
                timestamp: 0.0,
                built,
            });
            shared.snapshot_build = Arc::downgrade(&build);
            let pending = PendingCopy {
                shared: Arc::clone(&relay.shared),
                copies: shared.begin_snapshots(),
                build: Arc::downgrade(&build),
                done: done.clone(),
                endpoint: name.to_string(),
                oldest: shared.oldest(),
                holes: shared.holes(),
                unknown_before: shared.unknown_before(),
            };
            (done, build, pending)
        };
        let stream = relay
            .subscribe(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                ..Default::default()
            })
            .expect("snapshot sub");
        (relay, stream, done, build, pending)
    };

    let (relay1, mut stream1, _done1, _build1, pending1) =
        make_held("ipc:///tmp/unused-pending-snap-1");
    for seq in 4..=6 {
        emit_batch(&relay1, &synthetic_batch_for_rank(1, seq, 1));
    }
    let wake1 = Arc::new(CountWake(AtomicBool::new(false)));
    let waker1 = std::task::Waker::from(Arc::clone(&wake1));
    let mut cx1 = std::task::Context::from_waker(&waker1);
    assert!(futures::Stream::poll_next(stream1.as_mut(), &mut cx1).is_pending());
    assert_eq!(relay1.counts().subscribers_lagged, 1);
    emit_batch(&relay1, &synthetic_batch_for_rank(1, 7, 1));
    assert_eq!(relay1.shared.rank(1).history.oldest(), Some(5));
    assert!(wake1.0.load(Ordering::SeqCst));
    pending1.run();
    let (cut1, _, after1) = snapshot_then_live(&mut stream1, 4).await;
    assert_eq!(cut1, BTreeMap::from([(Some(0), 3), (Some(1), 3)]));
    assert_eq!(
        after1,
        vec![(Some(1), 4), (Some(1), 5), (Some(1), 6), (Some(1), 7)]
    );

    let (relay2, mut stream2, _done2, _build2, pending2) =
        make_held("ipc:///tmp/unused-pending-snap-2");
    let wake2 = Arc::new(CountWake(AtomicBool::new(false)));
    let waker2 = std::task::Waker::from(Arc::clone(&wake2));
    let mut cx2 = std::task::Context::from_waker(&waker2);
    assert!(futures::Stream::poll_next(stream2.as_mut(), &mut cx2).is_pending());
    for seq in 4..=6 {
        emit_batch(&relay2, &synthetic_batch_for_rank(1, seq, 1));
    }
    assert!(wake2.0.swap(false, Ordering::SeqCst));
    assert!(futures::Stream::poll_next(stream2.as_mut(), &mut cx2).is_pending());
    assert_eq!(relay2.counts().subscribers_lagged, 1);
    emit_batch(&relay2, &synthetic_batch_for_rank(1, 7, 1));
    assert_eq!(relay2.shared.rank(1).history.oldest(), Some(5));
    pending2.run();
    let (cut2, _, after2) = snapshot_then_live(&mut stream2, 4).await;
    assert_eq!(cut2, BTreeMap::from([(Some(0), 3), (Some(1), 3)]));
    assert_eq!(
        after2,
        vec![(Some(1), 4), (Some(1), 5), (Some(1), 6), (Some(1), 7)]
    );

    let (relay3, mut stream3, _done3, _build3, pending3) =
        make_held("ipc:///tmp/unused-pending-snap-3");
    let wake3 = Arc::new(CountWake(AtomicBool::new(false)));
    let waker3 = std::task::Waker::from(Arc::clone(&wake3));
    let mut cx3 = std::task::Context::from_waker(&waker3);
    assert!(futures::Stream::poll_next(stream3.as_mut(), &mut cx3).is_pending());
    for seq in 4..=7 {
        emit_batch(&relay3, &synthetic_batch_for_rank(1, seq, 1));
        assert!(wake3.0.swap(false, Ordering::SeqCst));
        assert!(futures::Stream::poll_next(stream3.as_mut(), &mut cx3).is_pending());
    }
    assert_eq!(relay3.counts().subscribers_lagged, 0);
    pending3.run();
    let (cut3, _, after3) = snapshot_then_live(&mut stream3, 4).await;
    assert_eq!(cut3, BTreeMap::from([(Some(0), 3), (Some(1), 3)]));
    assert_eq!(
        after3,
        vec![(Some(1), 4), (Some(1), 5), (Some(1), 6), (Some(1), 7)]
    );
}

#[tokio::test]
async fn subscriber_before_first_publication_refills_publisher_starting_at_one() {
    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-start-one", None, "kv", 2);
    cfg.history_batches = 3;
    let relay = KvEventRelay::new_with_capacity(cfg, 4);
    assert_eq!(relay.shared.live_cap, 2);
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    for seq in 1..=3 {
        emit_batch(&relay, &synthetic_batch_for_rank(1, seq, 1));
    }
    let mut seen = Vec::new();
    for _ in 0..3 {
        let b = read(&mut stream).await;
        seen.push((b.dp_rank, b.sequence_number));
    }
    assert_eq!(seen, vec![(Some(1), 1), (Some(1), 2), (Some(1), 3)]);
    assert_eq!(relay.counts().subscribers_lagged, 1);
    emit_batch(&relay, &synthetic_batch_for_rank(1, 4, 1));
    let b4 = read(&mut stream).await;
    assert_eq!((b4.dp_rank, b4.sequence_number), (Some(1), 4));

    let mut cfg_evict =
        RelayConfig::for_publisher("ipc:///tmp/unused-start-one-evict", None, "kv", 2);
    cfg_evict.history_batches = 3;
    let relay_evict = KvEventRelay::new_with_capacity(cfg_evict, 4);
    let mut s_evict = relay_evict
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("evict sub");
    for seq in 1..=4 {
        emit_batch(&relay_evict, &synthetic_batch_for_rank(1, seq, 1));
    }
    let st_evict = read_error(&mut s_evict).await;
    assert_eq!(st_evict.code(), tonic::Code::DataLoss);
    assert!(
        st_evict
            .message()
            .contains("history no longer reaches back"),
        "{st_evict}"
    );

    let mut cfg_zero =
        RelayConfig::for_publisher("ipc:///tmp/unused-start-zero-evict", None, "kv", 2);
    cfg_zero.history_batches = 3;
    let relay_zero = KvEventRelay::new_with_capacity(cfg_zero, 4);
    let mut s_zero = relay_zero
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("zero sub");
    for seq in 0..=3 {
        emit_batch(&relay_zero, &synthetic_batch_for_rank(1, seq, 1));
    }
    assert_eq!(relay_zero.shared.rank(1).started_at, Some(0));
    assert_eq!(relay_zero.shared.rank(1).history.oldest(), Some(1));
    assert_eq!(read_error(&mut s_zero).await.code(), tonic::Code::DataLoss);

    let mut cfg_hole =
        RelayConfig::for_publisher("ipc:///tmp/unused-start-one-hole", None, "kv", 2);
    cfg_hole.history_batches = 4;
    let relay_hole = KvEventRelay::new_with_capacity(cfg_hole, 4);
    let mut s_hole = relay_hole
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("hole sub");
    emit_batch(&relay_hole, &synthetic_batch_for_rank(1, 1, 1));
    relay_hole.shared.rank(1).history.push_lost(2);
    emit_batch(&relay_hole, &synthetic_batch_for_rank(1, 3, 1));
    emit_batch(&relay_hole, &synthetic_batch_for_rank(1, 4, 1));
    assert_eq!(read_error(&mut s_hole).await.code(), tonic::Code::DataLoss);

    let mut cfg_late = RelayConfig::for_publisher("ipc:///tmp/unused-start-two", None, "kv", 2);
    cfg_late.history_batches = 4;
    let relay_late = KvEventRelay::new_with_capacity(cfg_late, 4);
    let mut s_late = relay_late
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("late sub");
    for seq in 2..=4 {
        emit_batch(&relay_late, &synthetic_batch_for_rank(1, seq, 1));
    }
    assert_eq!(read_error(&mut s_late).await.code(), tonic::Code::DataLoss);

    let mut cfg_unk =
        RelayConfig::for_publisher("ipc:///tmp/unused-start-one-unknown", None, "kv", 2);
    cfg_unk.history_batches = 3;
    let relay_unk = KvEventRelay::new_with_capacity(cfg_unk, 4);
    let mut s_unk = relay_unk
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("unknown sub");
    for seq in 1..=3 {
        emit_batch(&relay_unk, &synthetic_batch_for_rank(1, seq, 1));
    }
    relay_unk.shared.rank(1).unknown_before = 1;
    assert_eq!(read_error(&mut s_unk).await.code(), tonic::Code::DataLoss);
}

#[tokio::test]
async fn subscriber_before_first_publication_refills_startup_clear_above_sequence_one() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let mut lab = start_rank_lab(2, 3).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    assert_eq!(lab.relay.shared.live_cap, 2);

    lab.prime_then_preload([]).await;
    assert_eq!(lab.relay.shared.restart_rank(0, Some(0)), 1);
    assert_eq!(lab.relay.shared.restart_rank(1, Some(1)), 2);

    let mut stream = lab.subscribe(0).expect("empty relay sub");
    let clear = cleared_payload();
    lab.publish(1, 2, &clear).await;
    lab.publish(1, 3, &store_payload(3.0, &[30], None)).await;
    lab.publish(1, 4, &store_payload(4.0, &[40], Some(30)))
        .await;
    wait_relayed(&lab.relay, 5).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 2);
    assert!(lab.relay.shared.rank(1).startup_clear);
    assert_eq!(lab.relay.shared.rank(1).started_at, Some(2));
    assert_eq!(lab.relay.shared.rank(1).history.oldest(), Some(2));

    let b2 = read(&mut stream).await;
    assert_eq!((b2.dp_rank, b2.sequence_number), (Some(1), 2));
    assert!(is_cleared(&b2.events[0]), "{b2:?}");
    let b3 = read(&mut stream).await;
    let b4 = read(&mut stream).await;
    assert_eq!(
        vec![
            (b3.dp_rank, b3.sequence_number),
            (b4.dp_rank, b4.sequence_number)
        ],
        vec![(Some(1), 3), (Some(1), 4)]
    );
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);

    lab.publish(1, 5, &store_payload(5.0, &[50], Some(40)))
        .await;
    let b5 = read(&mut stream).await;
    assert_eq!((b5.dp_rank, b5.sequence_number), (Some(1), 5));

    lab.publish(1, 2, &clear).await;
    timeout(MOCK_DEADLINE, async {
        while lab.relay.shared.global().generation < 3 || lab.relay.shared.rank(1).cursor != Some(2)
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("restarted startup clear relayed");
    assert!(lab.relay.shared.rank(1).startup_clear);
    assert_eq!(lab.relay.shared.rank(1).started_at, Some(2));

    let mut cfg_evict = RelayConfig::for_publisher("ipc:///tmp/unused-sc-evict", None, "kv", 2);
    cfg_evict.history_batches = 3;
    let relay_evict = KvEventRelay::new_with_capacity(cfg_evict, 4);
    let mut s_evict = relay_evict
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sc evict sub");
    relay_live_batch(&relay_evict, 1, 2, &clear);
    for seq in 3..=5 {
        relay_live_batch(
            &relay_evict,
            1,
            seq,
            &store_payload(seq as f64, &[seq as i64], None),
        );
    }
    assert_eq!(read_error(&mut s_evict).await.code(), tonic::Code::DataLoss);

    let mut cfg_hole = RelayConfig::for_publisher("ipc:///tmp/unused-sc-hole", None, "kv", 2);
    cfg_hole.history_batches = 4;
    let relay_hole = KvEventRelay::new_with_capacity(cfg_hole, 4);
    let mut s_hole = relay_hole
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sc hole sub");
    relay_live_batch(&relay_hole, 1, 2, &clear);
    relay_hole.shared.rank(1).history.push_lost(3);
    relay_live_batch(&relay_hole, 1, 4, &store_payload(4.0, &[4], None));
    relay_live_batch(&relay_hole, 1, 5, &store_payload(5.0, &[5], None));
    assert_eq!(read_error(&mut s_hole).await.code(), tonic::Code::DataLoss);

    let owned_clear = rmp_serde::to_vec_named(&serde_json::json!([
        2.0,
        [{"type": "AllBlocksCleared", "ownership": "kvcr"}],
        0
    ]))
    .expect("encodes");
    let mut cfg_owned = RelayConfig::for_publisher("ipc:///tmp/unused-sc-owned", None, "kv", 2);
    cfg_owned.history_batches = 3;
    let relay_owned = KvEventRelay::new_with_capacity(cfg_owned, 4);
    let mut s_owned = relay_owned
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sc owned sub");
    relay_live_batch(&relay_owned, 1, 2, &owned_clear);
    relay_live_batch(&relay_owned, 1, 3, &store_payload(3.0, &[3], None));
    relay_live_batch(&relay_owned, 1, 4, &store_payload(4.0, &[4], None));
    assert!(!relay_owned.shared.rank(1).startup_clear);
    assert_eq!(read_error(&mut s_owned).await.code(), tonic::Code::DataLoss);

    let mut cfg_late = RelayConfig::for_publisher("ipc:///tmp/unused-sc-late", None, "kv", 2);
    cfg_late.history_batches = 3;
    let relay_late = KvEventRelay::new_with_capacity(cfg_late, 4);
    let mut s_late = relay_late
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sc late sub");
    relay_live_batch(&relay_late, 1, 2, &store_payload(2.0, &[2], None));
    relay_live_batch(&relay_late, 1, 3, &clear);
    relay_live_batch(&relay_late, 1, 4, &store_payload(4.0, &[4], None));
    assert!(!relay_late.shared.rank(1).startup_clear);
    assert_eq!(read_error(&mut s_late).await.code(), tonic::Code::DataLoss);

    let mut cfg_reset = RelayConfig::for_publisher("ipc:///tmp/unused-sc-reset", None, "kv", 2);
    cfg_reset.history_batches = 3;
    let relay_reset = KvEventRelay::new_with_capacity(cfg_reset, 4);
    relay_live_batch(&relay_reset, 1, 2, &clear);
    assert!(relay_reset.shared.rank(1).startup_clear);
    assert_eq!(relay_reset.shared.restart_rank(1, Some(1)), 1);
    assert!(!relay_reset.shared.rank(1).startup_clear);
    let mut s_reset = relay_reset
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sc reset sub");
    for seq in 2..=4 {
        relay_live_batch(
            &relay_reset,
            1,
            seq,
            &store_payload(seq as f64, &[seq as i64], None),
        );
    }
    assert_eq!(read_error(&mut s_reset).await.code(), tonic::Code::DataLoss);
}

#[tokio::test]
async fn multi_rank_clear_preserves_publication_order_across_ranks() {
    let clear = cleared_payload();

    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-clear-order", None, "kv", 2);
    cfg.history_batches = 8;
    let relay = KvEventRelay::new_with_capacity(cfg, 8);
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    relay_live_batch(&relay, 1, 0, &clear);
    relay_live_batch(&relay, 0, 0, &store_payload(1.0, &[10], None));
    let first = read(&mut stream).await;
    let second = read(&mut stream).await;
    assert_eq!((first.dp_rank, first.sequence_number), (Some(1), 0));
    assert!(is_cleared(&first.events[0]), "{first:?}");
    assert_eq!((second.dp_rank, second.sequence_number), (Some(0), 0));
    assert_eq!(stored_hashes(&second), vec![(None, vec![10])]);

    relay_live_batch(&relay, 0, 1, &store_payload(2.0, &[20], None));
    relay_live_batch(&relay, 1, 1, &clear);
    let third = read(&mut stream).await;
    let fourth = read(&mut stream).await;
    assert_eq!((third.dp_rank, third.sequence_number), (Some(0), 1));
    assert_eq!(stored_hashes(&third), vec![(None, vec![20])]);
    assert_eq!((fourth.dp_rank, fourth.sequence_number), (Some(1), 1));
    assert!(is_cleared(&fourth.events[0]), "{fourth:?}");

    let mut hist = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("history sub");
    let h1 = read(&mut hist).await;
    let h2 = read(&mut hist).await;
    let h3 = read(&mut hist).await;
    let h4 = read(&mut hist).await;
    assert_eq!(
        vec![
            (h1.dp_rank, h1.sequence_number, is_cleared(&h1.events[0])),
            (h2.dp_rank, h2.sequence_number, is_cleared(&h2.events[0])),
            (h3.dp_rank, h3.sequence_number, is_cleared(&h3.events[0])),
            (h4.dp_rank, h4.sequence_number, is_cleared(&h4.events[0])),
        ],
        vec![
            (Some(1), 0, true),
            (Some(0), 0, false),
            (Some(0), 1, false),
            (Some(1), 1, true),
        ]
    );

    let mut cfg_lag = RelayConfig::for_publisher("ipc:///tmp/unused-clear-lag", None, "kv", 2);
    cfg_lag.history_batches = 8;
    let relay_lag = KvEventRelay::new_with_capacity(cfg_lag, 4);
    let mut s_lag = relay_lag
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("lag sub");
    relay_live_batch(&relay_lag, 1, 0, &clear);
    for seq in 0..=2 {
        relay_live_batch(
            &relay_lag,
            0,
            seq,
            &store_payload(seq as f64, &[100 + seq as i64], None),
        );
    }
    let l0 = read(&mut s_lag).await;
    assert_eq!((l0.dp_rank, l0.sequence_number), (Some(1), 0));
    assert!(is_cleared(&l0.events[0]), "{l0:?}");
    for seq in 0..=2 {
        let b = read(&mut s_lag).await;
        assert_eq!((b.dp_rank, b.sequence_number), (Some(0), seq));
    }
    assert_eq!(relay_lag.counts().subscribers_lagged, 1);

    let mut cfg_lag2 = RelayConfig::for_publisher("ipc:///tmp/unused-clear-lag2", None, "kv", 2);
    cfg_lag2.history_batches = 8;
    let relay_lag2 = KvEventRelay::new_with_capacity(cfg_lag2, 4);
    let mut s_lag2 = relay_lag2
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("lag2 sub");
    relay_live_batch(&relay_lag2, 0, 0, &store_payload(1.0, &[200], None));
    relay_live_batch(&relay_lag2, 1, 0, &clear);
    relay_live_batch(&relay_lag2, 1, 1, &store_payload(2.0, &[201], None));
    relay_live_batch(&relay_lag2, 1, 2, &store_payload(3.0, &[202], None));
    let k0 = read(&mut s_lag2).await;
    let k1 = read(&mut s_lag2).await;
    assert_eq!((k0.dp_rank, k0.sequence_number), (Some(0), 0));
    assert_eq!(stored_hashes(&k0), vec![(None, vec![200])]);
    assert_eq!((k1.dp_rank, k1.sequence_number), (Some(1), 0));
    assert!(is_cleared(&k1.events[0]), "{k1:?}");
    for seq in 1..=2 {
        let b = read(&mut s_lag2).await;
        assert_eq!((b.dp_rank, b.sequence_number), (Some(1), seq));
    }
    assert_eq!(relay_lag2.counts().subscribers_lagged, 1);
}

#[tokio::test]
async fn replay_prime_startup_clear_above_sequence_one_refills_without_data_loss() {
    let mut router = RouterSocket::new();
    let replay_endpoint = router
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("router binds")
        .to_string();
    let cfg = RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "ipc:///tmp/unused-prime-sc-0".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "ipc:///tmp/unused-prime-sc-1".to_string(),
                replay_endpoint: Some(replay_endpoint),
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 3,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: DEFAULT_LOAD_TICK,
        heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
    };
    let relay = KvEventRelay::new_with_capacity(cfg, 4);
    assert_eq!(relay.shared.live_cap, 2);

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("empty sub");

    let replies = vec![
        (2u64, cleared_payload()),
        (3u64, store_payload(3.0, &[30], None)),
        (4u64, store_payload(4.0, &[40], Some(30))),
    ];
    let responder = async {
        let req = timeout(MOCK_DEADLINE, router.recv())
            .await
            .expect("replay request in time")
            .expect("request");
        let frames = replay_request_frames(&req, 0);
        for (seq, payload) in replies {
            let mut reply = ZmqMessage::from(frames[0].clone());
            reply.push_back(Vec::new().into());
            reply.push_back(seq.to_be_bytes().to_vec().into());
            reply.push_back(payload.into());
            router.send(reply).await.expect("send reply");
        }
        let mut end = ZmqMessage::from(frames[0].clone());
        end.push_back(Vec::new().into());
        end.push_back((-1i64).to_be_bytes().to_vec().into());
        end.push_back(Vec::new().into());
        router.send(end).await.expect("send end");
    };

    let mut rlg = Relaying {
        config: &relay.config,
        source: &relay.config.sources[1],
        index: 1,
        shared: &relay.shared,
        normalizer: Normalizer::new(),
        progress: &relay.load_source,
        event_ids: (0, 0),
    };
    let ((), primed) = tokio::join!(responder, rlg.prime_from_replay());
    assert!(primed);

    assert!(relay.shared.rank(1).startup_clear);
    assert_eq!(relay.shared.rank(1).started_at, Some(2));
    assert_eq!(relay.shared.rank(1).history.oldest(), Some(2));
    assert_eq!(relay.shared.rank(1).unknown_before, 0);

    let b2 = read(&mut stream).await;
    let b3 = read(&mut stream).await;
    let b4 = read(&mut stream).await;
    assert_eq!((b2.dp_rank, b2.sequence_number), (Some(1), 2));
    assert!(is_cleared(&b2.events[0]), "{b2:?}");
    assert_eq!(
        vec![
            (b3.dp_rank, b3.sequence_number),
            (b4.dp_rank, b4.sequence_number)
        ],
        vec![(Some(1), 3), (Some(1), 4)]
    );
    assert_eq!(relay.counts().subscribers_lagged, 1);
}

#[tokio::test]
async fn single_rank_drains_pending_refill_before_second_lag_refill() {
    struct StaticLoad;
    impl LoadSource for StaticLoad {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad::default())
        }
    }

    for with_load in [false, true] {
        let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-1rank-refill", None, "kv", 1);
        cfg.history_batches = 3;
        cfg.load_tick = Duration::from_secs(60);
        cfg.heartbeat_interval = Duration::from_secs(60);
        let relay = KvEventRelay::new_with_capacity(cfg, 2);
        assert_eq!(relay.shared.live_cap, 2);
        if with_load {
            relay.set_load_source(Arc::new(StaticLoad));
        }

        let mut stream = relay
            .subscribe(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                ..Default::default()
            })
            .expect("sub");

        for seq in 0..=2 {
            emit_batch(&relay, &synthetic_batch_for_rank(0, seq, 1));
        }
        assert_eq!(read(&mut stream).await.sequence_number, 0);
        assert_eq!(read(&mut stream).await.sequence_number, 1);

        for seq in 3..=5 {
            emit_batch(&relay, &synthetic_batch_for_rank(0, seq, 1));
        }
        for expected in 2..=5 {
            let batch = read(&mut stream).await;
            assert_eq!(
                (batch.dp_rank, batch.sequence_number),
                (Some(0), expected),
                "with_load={with_load}"
            );
        }
    }
}

#[tokio::test]
async fn failed_or_stopped_snapshot_build_takes_precedence_over_lag_data_loss() {
    for fail_with_error in [true, false] {
        let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-snap-err-lag", None, "kv", 2);
        cfg.history_batches = 3;
        let relay = KvEventRelay::new_with_capacity(cfg, 4);
        assert_eq!(relay.shared.live_cap, 2);
        for seq in 0..=3 {
            relay.preload([
                synthetic_batch_for_rank(0, seq, 1),
                synthetic_batch_for_rank(1, seq, 1),
            ]);
        }
        let (done, _build, _pending) = {
            let mut shared = relay.shared.lock_all();
            let cuts = BTreeMap::from([
                (
                    Some(0),
                    RankCut {
                        through: 3,
                        unknown_before: 0,
                    },
                ),
                (
                    Some(1),
                    RankCut {
                        through: 3,
                        unknown_before: 0,
                    },
                ),
            ]);
            let (done, built) = watch::channel(None);
            let build = Arc::new(SnapshotBuild {
                cuts,
                generation: shared.generation,
                timestamp: 0.0,
                built,
            });
            shared.snapshot_build = Arc::downgrade(&build);
            let pending = PendingCopy {
                shared: Arc::clone(&relay.shared),
                copies: shared.begin_snapshots(),
                build: Arc::downgrade(&build),
                done: done.clone(),
                endpoint: "test".to_string(),
                oldest: shared.oldest(),
                holes: shared.holes(),
                unknown_before: shared.unknown_before(),
            };
            (done, build, pending)
        };

        let mut stream = relay
            .subscribe(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                ..Default::default()
            })
            .expect("snapshot sub");

        if fail_with_error {
            let _ = done.send(Some(Err("injected snapshot failure".to_string())));
        } else {
            drop(done);
            drop(_pending);
            let _ = &_build;
        }
        for seq in 4..=7 {
            emit_batch(&relay, &synthetic_batch_for_rank(1, seq, 1));
        }
        assert_eq!(relay.shared.rank(1).history.oldest(), Some(5));

        let status = read_error(&mut stream).await;
        assert_eq!(
            status.code(),
            tonic::Code::Internal,
            "fail_with_error={fail_with_error}: {status}"
        );
        if fail_with_error {
            assert!(
                status.message().contains("injected snapshot failure"),
                "{status}"
            );
        } else {
            assert!(status.message().contains("its build stopped"), "{status}");
        }
        read_end(&mut stream).await;
    }
}

#[test]
fn live_receivers_pop_fast_path_toctou_orders_clear_before_post_clear_store() {
    let make_clear = |rank: i32, seq: u64| common::KvEventBatch {
        sequence_number: seq,
        dp_rank: Some(rank),
        events: vec![common::KvCacheEvent {
            data: Some(kv_cache_event::Data::Cleared(
                common::KvCacheCleared::default(),
            )),
            ..Default::default()
        }],
        ..Default::default()
    };

    let core = Arc::new(RelayCore::new(2, 16, 1 << 20, 8));
    let mut rx = {
        let mut all = core.lock_all();
        LiveReceivers::subscribe(&core, &mut all)
    };
    assert_eq!((core.order(None), rx.1), (0, [0, 0, 0]));
    let _ = core.rank(1).live.send_batch(make_clear(1, 0), 1);
    let _ = core
        .rank(0)
        .live
        .send_batch(synthetic_batch_for_rank(0, 0, 1), 2);

    let Some(Ok(Live::Batch(first))) = rx.poll_all() else {
        panic!("expected clear batch first");
    };
    assert_eq!((first.rank, first.sequence, first.order), (Some(1), 0, 1));
    assert_eq!((rx.1[0], rx.1[1], rx.1[2]), (0, 1, 1));

    let Some(Ok(Live::Batch(second))) = rx.poll_all() else {
        panic!("expected post-clear store second");
    };
    assert_eq!(
        (second.rank, second.sequence, second.order),
        (Some(0), 0, 2)
    );
    assert_eq!((rx.1[0], rx.1[1], rx.1[2]), (1, 0, 2));
    assert!(rx.poll_all().is_none());

    let core_rev = Arc::new(RelayCore::new(2, 16, 1 << 20, 8));
    let mut rx_rev = {
        let mut all = core_rev.lock_all();
        LiveReceivers::subscribe(&core_rev, &mut all)
    };
    rx_rev.1[0] = 1;
    let _ = core_rev
        .rank(0)
        .live
        .send_batch(synthetic_batch_for_rank(0, 0, 1), 0);
    let _ = core_rev.rank(1).live.send_batch(make_clear(1, 0), 1);

    let Some(Ok(Live::Batch(pre))) = rx_rev.poll_all() else {
        panic!("expected pre-clear store first");
    };
    assert_eq!((pre.rank, pre.sequence, pre.order), (Some(0), 0, 0));
    assert_eq!((rx_rev.1[1], rx_rev.1[2]), (1, 0));

    let Some(Ok(Live::Batch(clr))) = rx_rev.poll_all() else {
        panic!("expected clear second");
    };
    assert_eq!((clr.rank, clr.sequence, clr.order), (Some(1), 0, 1));
    assert_eq!((rx_rev.1[1], rx_rev.1[2]), (0, 1));

    let core_refill = Arc::new(RelayCore::new(2, 16, 1 << 20, 8));
    let mut rx_refill = {
        let mut all = core_refill.lock_all();
        LiveReceivers::subscribe(&core_refill, &mut all)
    };
    let mut encoded = EncodedBatch::new(&synthetic_batch_for_rank(0, 0, 1));
    encoded.1 = 2;
    rx_refill.0[0].1.push_back(Live::Refill(encoded));
    let _ = core_refill.rank(1).live.send_batch(make_clear(1, 0), 1);

    let Some(Ok(Live::Batch(c))) = rx_refill.poll_all() else {
        panic!("expected clear before post-clear refill");
    };
    assert_eq!((c.rank, c.order), (Some(1), 1));
    assert_eq!((rx_refill.1[1], rx_refill.1[2]), (0, 1));
    let Some(Ok(Live::Refill(r))) = rx_refill.poll_all() else {
        panic!("expected post-clear refill second");
    };
    assert_eq!(r.1, 2);
    assert_eq!((rx_refill.1[1], rx_refill.1[2]), (0, 2));
}

#[test]
fn concurrent_multi_rank_relay_from_serializes_clear_against_stores() {
    let clear = cleared_payload();
    let cfg = RelayConfig::for_publisher("ipc:///tmp/unused-conc-clear", None, "kv", 2);
    let relay = KvEventRelay::new_with_capacity(cfg, 64);
    let mut rx = {
        let mut all = relay.shared.lock_all();
        LiveReceivers::subscribe(&relay.shared, &mut all)
    };

    let entered = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let rank0_guard = relay.shared.rank(0);
    std::thread::scope(|scope| {
        let relay_ref = &relay;
        let clear_ref = &clear;
        let entered_t = Arc::clone(&entered);
        let finished_t = Arc::clone(&finished);
        scope.spawn(move || {
            entered_t.store(true, Ordering::Release);
            relay_live_batch(relay_ref, 1, 0, clear_ref);
            finished_t.store(true, Ordering::Release);
        });

        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        for _ in 0..128 {
            std::thread::yield_now();
        }
        assert!(!finished.load(Ordering::Acquire));
        assert_eq!(relay.shared.order(None), 0);
        assert!(rx.poll_all().is_none());

        let w = rank0_guard
            .live
            .send_batch(synthetic_batch_for_rank(0, 0, 1), 0);
        drop(rank0_guard);
        wake_all(w);
    });
    assert!(finished.load(Ordering::Acquire));
    assert_eq!(relay.shared.order(None), 2);

    relay_live_batch(&relay, 0, 1, &store_payload(2.0, &[20], None));
    let mut delivered = Vec::new();
    while let Some(Ok(Live::Batch(b))) = rx.poll_all() {
        delivered.push((b.rank, b.sequence, b.order));
    }
    assert_eq!(
        delivered,
        vec![(Some(0), 0, 0), (Some(1), 0, 1), (Some(0), 1, 2)]
    );

    const STORES: u64 = 600;
    const CLEARS: u64 = 200;
    let mut stress_cfg =
        RelayConfig::for_publisher("ipc:///tmp/unused-conc-clear-stress", None, "kv", 2);
    stress_cfg.history_batches = 4_096;
    let stress = KvEventRelay::new_with_capacity(stress_cfg, 4_096);
    let mut stress_rx = {
        let mut all = stress.shared.lock_all();
        LiveReceivers::subscribe(&stress.shared, &mut all)
    };
    let store_bytes = store_payload(1.0, &[42], None);
    let barrier = std::sync::Barrier::new(3);

    std::thread::scope(|scope| {
        let s0 = &stress;
        let sb = &store_bytes;
        let b0 = &barrier;
        scope.spawn(move || {
            let mut rlg = Relaying {
                config: &s0.config,
                source: &s0.config.sources[0],
                index: 0,
                shared: &s0.shared,
                normalizer: Normalizer::new(),
                progress: &s0.load_source,
                event_ids: (0, 0),
            };
            b0.wait();
            for seq in 0..STORES {
                rlg.relay_live(seq, super::decode(sb, seq));
            }
        });

        let s1 = &stress;
        let cb = &clear;
        let b1 = &barrier;
        scope.spawn(move || {
            let mut rlg = Relaying {
                config: &s1.config,
                source: &s1.config.sources[1],
                index: 1,
                shared: &s1.shared,
                normalizer: Normalizer::new(),
                progress: &s1.load_source,
                event_ids: (0, 0),
            };
            b1.wait();
            for seq in 0..CLEARS {
                rlg.relay_live(seq, super::decode(cb, seq));
            }
        });

        barrier.wait();
        let mut max_order = 0u64;
        let mut last_clear = None::<u64>;
        let mut next_seq = [0u64; 2];
        let mut total = 0u64;
        while total < STORES + CLEARS {
            let Some(item) = stress_rx.poll_all() else {
                std::thread::yield_now();
                continue;
            };
            let Ok(Live::Batch(live)) = item else {
                panic!("unexpected non-batch or lag during concurrent clear stress");
            };
            let rank = usize::try_from(live.rank.expect("rank")).expect("rank index");
            assert_eq!(live.sequence, next_seq[rank]);
            next_seq[rank] += 1;
            assert!(
                live.order >= max_order,
                "cross-rank clear ordering inverted: order {} after {}",
                live.order,
                max_order
            );
            max_order = live.order;
            if rank == 1 {
                assert_eq!(live.order % 2, 1);
                if let Some(prev) = last_clear {
                    assert!(live.order > prev);
                }
                last_clear = Some(live.order);
            } else {
                assert_eq!(live.order % 2, 0);
            }
            total += 1;
        }
        assert_eq!(next_seq, [STORES, CLEARS]);
        assert_eq!(stress.shared.order(None), CLEARS * 2);
    });
}

#[tokio::test]
async fn single_oversized_batch_lag_refill_succeeds_via_history_fits() {
    let b0 = EncodedBatch::new(&synthetic_batch_for_rank(0, 0, 16));
    let b1 = EncodedBatch::new(&synthetic_batch_for_rank(0, 1, 16));
    let tiny = History::new(4, 1);
    assert!(tiny.fits(std::iter::empty()).is_some());
    assert!(tiny.fits(std::iter::once(&b0)).is_some());
    assert!(tiny.fits([&b0, &b1].into_iter()).is_none());
    assert!(History::new(1, 1 << 20)
        .fits([&b0, &b1].into_iter())
        .is_none());
    assert!(History::new(4, 1 << 20)
        .fits([&b0, &b1].into_iter())
        .is_some());

    let mut cfg = RelayConfig::for_publisher("ipc:///tmp/unused-oversized-refill", None, "kv", 1);
    cfg.history_batches = 4;
    cfg.history_bytes = 1;
    let relay = KvEventRelay::new_with_capacity(cfg, 2);
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("sub");

    emit_batch(&relay, &synthetic_batch_for_rank(0, 0, 16));
    assert_eq!(read(&mut stream).await.sequence_number, 0);

    for _ in 0..2 {
        let _ = relay
            .shared
            .rank(0)
            .live
            .send(Live::Restart { generation: 0 });
    }
    emit_batch(&relay, &synthetic_batch_for_rank(0, 1, 16));
    let recovered = read(&mut stream).await;
    assert_eq!((recovered.dp_rank, recovered.sequence_number), (Some(0), 1));
    assert_eq!(relay.counts().subscribers_lagged, 1);

    let mut cfg2 =
        RelayConfig::for_publisher("ipc:///tmp/unused-oversized-refill-2", None, "kv", 2);
    cfg2.history_batches = 4;
    cfg2.history_bytes = 1;
    let relay2 = KvEventRelay::new_with_capacity(cfg2, 4);
    let mut stream2 = relay2
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .expect("2-rank sub");

    emit_batch(&relay2, &synthetic_batch_for_rank(0, 0, 16));
    assert_eq!(read(&mut stream2).await.sequence_number, 0);

    emit_batch(&relay2, &synthetic_batch_for_rank(1, 0, 1));
    for _ in 0..2 {
        let _ = relay2
            .shared
            .rank(0)
            .live
            .send(Live::Restart { generation: 0 });
    }
    emit_batch(&relay2, &synthetic_batch_for_rank(0, 1, 16));
    let r1 = read(&mut stream2).await;
    assert_eq!((r1.dp_rank, r1.sequence_number), (Some(1), 0));

    for _ in 0..2 {
        let _ = relay2
            .shared
            .rank(0)
            .live
            .send(Live::Restart { generation: 0 });
    }
    emit_batch(&relay2, &synthetic_batch_for_rank(0, 2, 16));
    let err = read_error(&mut stream2).await;
    assert_eq!(err.code(), tonic::Code::DataLoss);
    assert!(
        err.message()
            .contains("its refill queue hit the history limit"),
        "{err}"
    );
    read_end(&mut stream2).await;
}
