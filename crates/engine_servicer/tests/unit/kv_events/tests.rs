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
use crate::{
    kv_state::CHUNK_BLOCKS,
    kv_wire::WireBatch,
    testing::{self, captured_logs},
};

/// A state the relay reads loads from: one rank's fixed record and a
/// fresh engine link (nothing reported yet).
struct FixedLoads {
    rank: i32,
    record: common::EngineLoad,
    engine: EngineLink,
}

impl RankLoads for FixedLoads {
    fn rank_load_with_status(&self, dp_rank: Option<i32>) -> Option<(common::EngineLoad, bool)> {
        (dp_rank.is_none() || dp_rank == Some(self.rank)).then(|| (self.record.clone(), true))
    }

    fn engine_link(&self) -> &EngineLink {
        &self.engine
    }

    fn rank_count(&self) -> usize {
        1
    }
}

#[test]
fn load_from_state_adds_the_links_liveness_and_ends_with_the_state() {
    // The state's record carries stale figures in the three liveness
    // fields; the link has reported nothing, so the source must replace
    // them with its `None`s.
    let state = Arc::new(FixedLoads {
        rank: 1,
        record: common::EngineLoad {
            running_requests: 3,
            engine_silence_ms: Some(7),
            engine_reports_steps: Some(true),
            prefill_pending_tokens: Some(11),
            ..common::EngineLoad::default()
        },
        engine: EngineLink::default(),
    });
    assert_eq!(state.engine.output_silence_ms(), None, "a fresh link");
    let source = LoadFromState(Arc::downgrade(&state));
    let record = source.load(Some(1)).expect("the state's record");
    assert_eq!(record.running_requests, 3);
    assert_eq!(record.dp_rank_count, Some(1));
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

/// The relay dials at the servicer's start, minutes before the engine
/// binds its publisher: a publisher bound seconds later is joined within
/// a second of the bind (the relay's own knock every second), not at the
/// ZMQ crate's own back-off (50 ms doubling to 30 s), which would put the
/// join after a planned warm-up.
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
    // The engine's start: by now the crate's own back-off would be
    // sleeping for seconds between dials.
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
    // The subscription is live: the publisher's first batch is relayed.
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

/// A relay whose dial fails for good (an endpoint no transport serves)
/// has nothing a warm-up should wait for; its subscriptions say why.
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
        })
        .err()
        .expect("a down relay refuses");
    assert_eq!(refused.code(), tonic::Code::Internal);
    assert!(refused.message().contains("is down"), "{refused}");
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

/// The sources of a data-parallel publisher are laid out as the engines
/// lay their ranks out (and as the Python relay derives them): rank `r`
/// on the base port plus `r`, its replay socket likewise.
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
    // No replay socket; a width below one is one rank.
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

/// The golden batches convert to exactly what the Python relay produced
/// for them: sha256 hashes reduced to their low 64 bits, an unaligned
/// store skipped but its event id consumed, `lora_id` and the parent
/// carried, `dp_rank` set only when the publisher set it.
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

/// The batch array may omit the trailing rank and may grow new fields;
/// an event of a type this relay does not convert is skipped on its own
/// (consuming its event id), as the Python relay skips unknown types.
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

    // A shorter sequence frame zero-extends, as `int.from_bytes` does.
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

/// A local publisher (and replay ROUTER when asked) with a started relay.
async fn start_lab(history_batches: usize, with_replay: bool) -> Lab {
    let mut lab = start_lab_unanswered(history_batches, with_replay).await;
    if with_replay {
        // The relay asks the replay socket for the publisher's start
        // before anything else; this publisher has nothing yet.
        lab.answer_replay(0, &[]).await;
    }
    lab
}

/// [`start_lab`] leaving the relay's start replay request unanswered.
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

/// A load source the tests steer: the record the relay attaches, and how
/// often it was asked.
struct StubLoads {
    record: Mutex<common::EngineLoad>,
    asked: AtomicU64,
    /// Live batches the relay reported as the engine's progress.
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

    /// Live batches reported as the engine's progress so far.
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

/// Wait until `loads` heard of `count` live batches.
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

/// A relay with a load source and short record intervals (`tick`,
/// heartbeat, backoff), primed with sequence 0.
async fn start_lab_with_loads(
    loads: Arc<StubLoads>,
    tick: Duration,
    heartbeat: Duration,
    backoff: Duration,
) -> Lab {
    start_lab_with_loads_at(loads, tick, heartbeat, backoff, true).await
}

/// [`start_lab_with_loads`], with or without the publisher's first batch.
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

/// Every batch a subscriber receives, whether from the history, live or
/// a snapshot chunk, carries the servicer's load record, numbered per
/// stream; a relay without a source sends none.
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
    // History first (0 and 1), then live (2).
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
    // On a multi-rank publisher, every rank's first record carries its own
    // telemetry so later ranks are not starved by rank 0's initial record.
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
    // Busy event streams refresh telemetry once `heartbeat_interval` elapses,
    // even when events arrive continuously without a quiet heartbeat pause.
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
    // A snapshot chunk (the window of this second lab has no start).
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
    // No source: no record.
    let mut plain = start_lab(10, false).await;
    plain.prime().await;
    let mut bare = plain.subscribe(0).expect("history");
    assert!(read(&mut bare).await.load.is_none());
}

/// While the publisher is quiet the stream still speaks: a `load_only`
/// batch (no events, the last sequence repeated) when the record moved,
/// a heartbeat after the interval, and after two unchanged heartbeats
/// only every backoff interval.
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
    // A change with no KV event: a load-only batch within a tick or two.
    let started = Instant::now();
    loads.set(5, 2);
    let change = read(&mut stream).await;
    let record = record_of(&change);
    assert!(load_only_marker(&change), "{change:?}");
    assert_eq!((change.sequence_number, change.events.len()), (0, 0));
    assert_eq!((record.running_requests, record.waiting_requests), (5, 2));
    // A heartbeat carries the telemetry.
    assert_eq!(record.cache_hit_rate, Some(0.5));
    assert!(
        started.elapsed() < Duration::from_millis(150),
        "the change took {:?}",
        started.elapsed()
    );
    // Nothing changes: heartbeats at the interval, then at the backoff.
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
    // A real batch resets the backoff and carries the record itself.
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

/// A tick reads the source once: the record read for the change check is
/// the one a heartbeat carries. With the tick, the heartbeat interval and
/// the backoff equal, every tick sends, so the reads count the ticks.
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
    // The tick after the tenth heartbeat may have read already.
    assert!(
        (10..=11).contains(&reads),
        "{reads} reads of the source for ten heartbeats"
    );
}

/// A frozen engine's record changes in nothing but its silence; that goes
/// out once a second, so a subscriber's wedge threshold is met within a
/// second of the engine crossing it instead of at the heartbeat backoff.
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

/// A batch read live off the publisher is the engine's progress and the
/// load source hears of it once per batch; a duplicate, the relay's own
/// `load_only` heartbeats and the batches the engine's replay gives back
/// for a late join are not, and it hears nothing of them.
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
    // The prime's first sequence 0 was live; its repeats were duplicates.
    wait_progress(&loads, 1).await;
    let batch2 = golden::bytes(golden::BATCH2);
    lab.publish(1, &batch2).await;
    wait_relayed(&lab.relay, 2).await;
    wait_progress(&loads, 2).await;
    // Heartbeats to a subscriber are the relay's own, not the engine's.
    let mut stream = lab.subscribe(0).expect("history");
    let mut beats = 0;
    while beats < 2 {
        if load_only_marker(&read(&mut stream).await) {
            beats += 1;
        }
    }
    // The publisher repeating its last sequence.
    lab.publish(1, &batch2).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(lab.relay.counts().relayed, 2, "a duplicate is not relayed");
    assert_eq!(
        loads.progress(),
        2,
        "two heartbeats and a duplicate are not progress"
    );
    // A relay that joins a publisher late fills the start from the engine's
    // replay: those batches are history; the live one is progress.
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

/// A relay whose replay socket is not bound yet: the relay keeps asking
/// for the publisher's start until it is.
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

/// Polls the relay (250 times, 20 ms apart) until it has relayed `count`
/// batches; fails the test naming the count it saw.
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

    /// The subscription reaches the publisher a moment after the
    /// connect; publish sequence 0 until the relay has it.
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
        })
    }

    /// [`Self::subscribe`] as a gateway that knows `load_only` does: it
    /// asks for the records before the publisher's first batch.
    fn subscribe_from_the_start(
        &self,
        cursor: u64,
    ) -> Result<BoxStream<common::KvEventBatch>, Status> {
        self.relay.subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: cursor,
            load_records_before_first_batch: true,
            loads_only: false,
        })
    }

    /// Answer the next replay request as vLLM's ROUTER does, with
    /// `replies` and the end marker; the request must ask from `start`.
    async fn answer_replay(&mut self, start: u64, replies: &[(u64, Vec<u8>)]) {
        let router = self.router.as_mut().expect("a replay socket");
        let request = timeout(MOCK_DEADLINE, router.recv())
            .await
            .expect("a replay request in time")
            .expect("request");
        let frames = replay_request_frames(&request, start);
        self.send_replay(&frames, replies).await;
    }

    /// Publish `sequence` (the subscription reaches the publisher a
    /// moment after the connect) until the relay asks the replay socket,
    /// which it must do from `start`; the request's frames.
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

    /// The next replay request, which must ask from `start`; its frames.
    async fn replay_requested(&mut self, start: u64) -> Vec<Vec<u8>> {
        let router = self.router.as_mut().expect("a replay socket");
        let request = timeout(Duration::from_secs(5), router.recv())
            .await
            .expect("a replay request in time")
            .expect("request");
        replay_request_frames(&request, start)
    }

    /// Reply to the request `frames` with `replies` and no end marker, as
    /// vLLM's ROUTER does once its send high-water mark drops the rest of
    /// its burst.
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

    /// Reply to the request `frames` with `replies` and the end marker.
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

/// A replay request's frames (`[identity, empty, start]`), checked to
/// ask from `start`.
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

// The stream reads wait under the suite's standing deadline, not a shorter
// one of their own: a loaded host holds a single read of a busy case for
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

    // The newest sequence as the cursor: nothing owed, live from here.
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
    // The window is 7..=9: cursor 6 wants 7, served; cursor 5 wants 6, gone.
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
    // Everything since the publisher's first batch is here: hand it over.
    let mut stream = lab.subscribe(0).expect("live");
    for expected in 0..=2 {
        assert_eq!(read(&mut stream).await.sequence_number, expected);
    }
    lab.publish(3, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 3);

    // A relay that joined after the publisher's first batches has an
    // incomplete window: what it knows of the state, as a snapshot cut
    // at its newest sequence, then live.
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

    // 2 and 3 never reach the SUB; 4 reveals the gap.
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
    // The replay stops at the gap's end: the batch that revealed the gap
    // comes live, not from the replay.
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
    // The window is complete: a cursor inside it is served across the
    // recovered stretch.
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
    // The window has a hole, so it is not the publisher's whole state: a
    // subscriber without a cursor gets the snapshot (both copies of block
    // 42, from sequences 1 and 4) cut at 4, then live.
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
    // The engine's buffer starts at 3: 1 and 2 are gone for good.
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

    // The publisher restarts and counts from 0 again.
    lab.publish(0, &batch2).await;
    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(status.message().contains("restarted"));
    read_end(&mut stream).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    // The old incarnation's cursor is refused; the new one's complete
    // history is handed to a fresh subscriber.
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
        history: History::new(10, usize::MAX),
        cursor: Some(500),
        started_at: Some(0),
        unknown_before: 0,
        cleared: false,
        flushed_at: None,
        unprimed_flushed_at: None,
        flush_epoch: 0,
        flushed_unprimed: false,
        replayed_ahead: None,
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
    // Under a cursor of 1, a repeated 1 is a duplicate unless it clears.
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
    // A replay relayed 495..=500 past the last live batch (499 did not
    // decode): a live batch with the payload its sequence was replayed with
    // is that batch's copy; another payload is a publisher that restarted
    // since.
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

/// SGLang's first batch after a start carries `AllBlocksCleared`; under a
/// sequence the relay already passed it is a restart, not a duplicate.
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
    // A repeated sequence without a clear is a duplicate.
    lab.publish(3, &batch2).await;
    lab.publish(4, &batch2).await;
    assert_eq!(read(&mut stream).await.sequence_number, 4);

    // The engine comes back and its startup clear lands on a sequence
    // the relay already passed.
    lab.publish(2, &cleared_payload()).await;
    let status = read_error(&mut stream).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert_eq!(lab.relay.counts().publisher_restarts, 1);
    // The new incarnation began at 2 with the clear: nothing is live, and
    // a fresh subscriber is told so by a snapshot of one clear, cut at 2.
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!((chunk.sequence_number, chunk.events.len()), (2, 1));
    assert!(is_cleared(&chunk.events[0]));
    lab.publish(3, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 3);
}

/// A counter back at 0 or 1 after a cursor above them is a restart even
/// when nothing else says so (the mock engine's restart-publisher hook,
/// a vLLM process restart: no clear on that wire).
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
    // The new incarnation started at 1, not 0: its window is not complete
    // from the publisher's first batch, so a fresh subscriber gets the
    // new incarnation's state as a snapshot (the restart emptied the old
    // one), then live.
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 1);
    assert_eq!(stored_hashes(&chunk), vec![(Some(41), vec![42])]);
    lab.publish(2, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 2);
    let mut resumed = lab.subscribe(1).expect("inside the new window");
    assert_eq!(read(&mut resumed).await.sequence_number, 2);
}

/// A publisher already counting when the relay's subscription reaches
/// it: the relay asks the engine's replay for everything from 0 before
/// relaying what it saw, and the window is the publisher's whole life.
#[tokio::test]
async fn a_publisher_already_counting_when_the_relay_joins_is_replayed_from_its_start() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    // Sequences 0..=2 went out before the subscription landed; 3 is the
    // first the relay sees, and it must ask for 0 before relaying it.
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
    // The replay stops at the gap's end: the batch that revealed the gap
    // comes live, not from the replay.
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

/// vLLM's replay ROUTER sends its whole buffer in one burst and drops
/// what its send high-water mark (1,000 messages) does not hold, end
/// marker included: a page that goes quiet without an end marker is asked
/// again from after its last batch, so a join replays the whole buffer.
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
    // The replay stops at the gap's end: the batch that revealed the gap
    // comes live, not from the replay.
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

/// An end marker on a page that reached the engine's send mark may have
/// got in after the mark dropped the batches before it: the next page
/// confirms it, and an end marker on a page under the mark is the end.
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
    // The replay stops at the gap's end: the batch that revealed the gap
    // comes live, not from the replay.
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

/// The engine's buffer rolled past a page's next sequence before it was
/// asked: the next page starts later, and what lies between is lost.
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
    // The replay stops at the gap's end: the batch that revealed the gap
    // comes live, not from the replay.
    assert_eq!(
        (counts.gap_batches_recovered, counts.gap_batches_lost),
        (3, 2),
        "{counts:?}"
    );
}

/// A gap whose replay buffer already rolled past the gap's end (the
/// publisher's send mark dropped more than the engine still buffers): the
/// gap is lost, and nothing past its end is relayed ahead of the live
/// socket, which would read every live batch after it as a regression.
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

/// A page whose burst skips ahead lost the middle of it at the mark: the
/// page ends before the skip, and the next asks from the first missing.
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

/// The replay that answers a late join may itself start past 0 (the
/// engine's buffer rolled): what it gives is relayed, the sequences
/// before it are holes and counted as unknown, a subscriber from zero
/// gets a snapshot that says so, and cursors inside the holes are served
/// past them.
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
    // The replay stops at the gap's end: the batch that revealed the gap
    // comes live, not from the replay.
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
    // A cursor inside the unknown stretch resumes at the first batch
    // after it; the gateway settles the jump as a gap of its own.
    let mut resumed = lab.subscribe(2).expect("served past the holes");
    for expected in [5, 6, 7] {
        assert_eq!(read(&mut resumed).await.sequence_number, expected);
    }
    lab.publish(8, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 8);
    assert_eq!(read(&mut resumed).await.sequence_number, 8);
}

/// Without a replay socket a late join cannot be filled: the sequences
/// before the first seen are holes, counted as unknown, and the snapshot
/// a fresh subscriber gets carries the count instead of passing as whole.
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
    // Cursors in the unknown stretch are served from the first batch.
    let mut resumed = late.subscribe(3).expect("served past the holes");
    assert_eq!(read(&mut resumed).await.sequence_number, 5);
    late.publish(6, &batch2).await;
    assert_eq!(read(&mut resumed).await.sequence_number, 6);
    assert_eq!(read(&mut fresh).await.sequence_number, 6);
    assert_eq!(late.relay.counts().out_of_range, 0);
}

/// The batches before a late join matter until the engine clears its
/// cache: nothing from before a clear is live, so a snapshot taken after
/// one is whole and says so, while the lifetime counter keeps the late
/// start on record.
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
    // The engine resets its cache: BATCH1 ends with its clear.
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

/// The same when the clear comes back from the engine's replay: a replay
/// that starts past 0 leaves the earlier sequences unknown, but a clear
/// among the batches it gave makes them irrelevant to a snapshot.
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

/// A publisher that counts from 1 (the mock engine) or whose first batch
/// is its startup clear (SGLang) has nothing before it to ask for.
#[test]
fn a_first_batch_at_the_counters_start_or_with_a_clear_is_not_a_late_join() {
    assert!(!joined_late(0, false));
    assert!(!joined_late(1, false));
    assert!(joined_late(2, false));
    assert!(!joined_late(2, true));
    assert!(joined_late(500, false));
}

/// A publisher that published at registration and nothing since: the
/// relay never gets a live batch to notice it by, so it takes the
/// replay's buffer at start, before any live batch, and a subscriber
/// from zero gets those blocks.
#[tokio::test]
async fn the_relay_takes_the_publishers_replay_at_start_before_any_live_batch() {
    let mut lab = start_lab_without_replay_socket_yet().await;
    let (lab, replay_endpoint) = (&mut lab.0, lab.1);
    let batch2 = golden::bytes(golden::BATCH2);
    // The engine comes up a moment after the servicer: the first attempt
    // found no replay socket, the retry finds it.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut router = RouterSocket::new();
    router.bind(&replay_endpoint).await.expect("replay binds");
    lab.router = Some(router);
    // The mock counts from 1: sequences 1..=3 went out at registration.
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
    // Nothing live ever came; the state is served from zero as a snapshot
    // cut at 3 (a window from 1 is not complete from 0).
    let mut fresh = lab.subscribe(0).expect("a snapshot");
    let chunk = read(&mut fresh).await;
    assert_eq!(chunk.sequence_number, 3);
    assert_eq!(chunk.snapshot.as_ref().map(|chunk| chunk.blocks), Some(3));
    assert_eq!(
        chunk.snapshot.as_ref().map(|chunk| chunk.unknown_before),
        Some(0)
    );
    // Live continues from the publisher's next sequence.
    lab.publish(4, &batch2).await;
    assert_eq!(read(&mut fresh).await.sequence_number, 4);
    let mut resumed = lab.subscribe(2).expect("inside the window");
    for expected in [3, 4] {
        assert_eq!(read(&mut resumed).await.sequence_number, expected);
    }
}

/// The start replay answered empty, then the publisher spoke (the mock's
/// registration batches) without the subscription catching them, and
/// never again: the first subscriber from zero finds the relay empty,
/// which makes it ask the replay once more, and receives the batches.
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
    // The next subscriber from zero gets the state the relay now holds
    // (a snapshot: the window starts at 1), and asks nothing more.
    let mut next = lab.subscribe(0).expect("a snapshot");
    assert_eq!(read(&mut next).await.sequence_number, 4);
    assert_eq!(lab.relay.counts().served_snapshots, 1);
}

/// A replay whose buffer rolled before the relay started marks what it
/// no longer holds as unknown, as the late-join path does.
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
/// One publisher per rank, as a data-parallel engine runs them, each on
/// its own port, with a started relay over all of them.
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

    /// Each subscription reaches its publisher a moment after the
    /// connect: publish sequence 0 (a store of block 1) on every rank
    /// until the relay has them all.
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
        })
    }
}

/// `(rank, sequence)` of the next `count` batches of `stream`.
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

/// A worker with two attention-DP ranks publishes two streams, each under
/// its own sequence counter: the relay subscribes to both endpoints,
/// keeps each rank's own numbers, stamps every batch with its socket's
/// rank (the payloads here all name rank 0) and records both ranks'
/// blocks; a subscriber from zero gets both windows, rank by rank, then
/// the live stream of each.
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

/// A load source whose record names its rank: `running_requests` is the
/// rank plus one.
struct RankedLoads;

impl LoadSource for RankedLoads {
    fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        Some(common::EngineLoad {
            running_requests: u32::try_from(dp_rank?).ok()? + 1,
            ..Default::default()
        })
    }
}

/// A quiet rank keeps reporting. On a relay over two ranks each rank's
/// `load_only` batches come on the rank's own clock, repeat the rank's own
/// last sequence and carry the rank's own record, whichever rank published
/// last: a gateway that takes the pushed records counts a rank whose
/// records stop as unreachable.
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
    // Rank 1 publishes last, then nobody does.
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

/// A quiet rank keeps reporting while the other rank publishes faster than
/// the tick: the tick is a deadline that stands across batches, so rank 1's
/// `load_only` batches keep coming between rank 0's batches, with rank 1's
/// own last sequence and record.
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
    // Rank 0 publishes about every 10 ms, under the 20 ms tick, for 0.8 s.
    let mut quiet_ranks_beats = Vec::new();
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

/// A stream resumed at the publisher's newest sequence is owed nothing from
/// the history, and while the publisher stays quiet its `load_only` batches
/// repeat the cursor it came with: the rank's entry in `sent` starts at the
/// cursor, before the stream's first batch.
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

/// The request carries one cursor and a relay over several ranks cannot
/// tell what the gateway holds of the others (nothing below it may be
/// resent on a fresh stream): the cursor is refused, and the
/// resubscription from zero the gateway answers with gets every window.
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

/// Once a window rolled, a subscriber from zero gets the state snapshot:
/// one chunk per rank here, each stamped at its own rank's cursor, so
/// each rank's live stream continues right after its chunk.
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

/// One rank's publisher starting over ends live streams as any restart
/// does, but clears that rank's window and blocks only: a fresh
/// subscriber gets the other rank's window as it was and the restarted
/// rank's new incarnation from its start.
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

/// A publisher batch on rank 0 with one `BlockStored`: `hashes` chained
/// from `parent`, two tokens per block, stamped `ts`.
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

/// `(parent, hashes)` of every stored event of a batch, in order.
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

/// Once the window has rolled, a subscriber without a cursor gets the
/// live set as a snapshot cut at the newest sequence, then live events
/// from the next one; a batch published between the subscription and
/// the first poll follows the snapshot, once.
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
    // Published before the first poll: must follow the snapshot.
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

/// A cursor below the window is still refused, and the resubscription
/// from zero the gateway answers with gets the snapshot.
#[tokio::test]
async fn a_stale_cursor_below_the_window_is_refused_and_zero_gets_the_snapshot() {
    let mut lab = start_lab(2, false).await;
    lab.prime().await;
    for seq in 1..=4 {
        lab.publish(seq, &store_payload(seq as f64, &[seq as i64 * 10], None))
            .await;
    }
    wait_relayed(&lab.relay, 5).await;
    // The window is 3..=4; cursor 1 wants 2, gone.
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

/// A relayed batch of `blocks` chained device blocks of 16 tokens on rank 0.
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

/// Publish `sequences` one at a time, each stamped with its publish time
/// and read back on `live` before the next: the relay's latency per
/// batch in milliseconds.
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

/// A large worker's pool (676k blocks) behind a rolled window: the
/// snapshot is cut atomically at the relay's cursor while live batches
/// stream through to another subscriber, which sees no stall beyond the
/// one pass under the lock; the snapshot subscriber, not read until the
/// cut is long past, gets every chunk and then the live stream from the
/// cut, nothing twice and nothing missing.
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
    // The SUB connects asynchronously: publish the next sequence until it lands.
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

    // The snapshot is taken while live batches keep flowing to `live`.
    let relay = Arc::clone(&lab.relay);
    let taking = tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let stream = relay.subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            loads_only: false,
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

    // Not read until now: the chunks come whole, then live from the cut.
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
        // Every live batch up to the cut stored one block: the state and
        // the cut agree, so the collection and the cursor were one guard.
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

/// `batches` synthetic batches per rank (sequences `1..=batches`) of
/// `per_batch` blocks each, for [`KvEventRelay::preload`].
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

/// A snapshot subscription's chunks, then the next `live` batches as
/// `(rank, sequence)`: the cut per rank (its last chunk's stamp), the
/// blocks every chunk claims, and the batches after the chunks.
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

/// A gateway fleet rolling out (four replicas, one subscription per rank
/// worker: sixteen from zero at once) against a large DP4 state: one
/// snapshot is cut and built for all of them, the subscribe calls return
/// at once and the runtime's workers keep ticking while it builds (the
/// copy runs on the blocking pool in short holds of the lock), every
/// subscriber gets the same cut, and the live batches after it reach each
/// exactly once.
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

    // Another task's tick latency on the same runtime while the fleet subscribes.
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
    // The first chunk of each is the build done.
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

/// A subscriber from zero that comes after the shared snapshot was cut
/// joins it while another still holds it: the same chunks, then the
/// batches each rank relayed since the cut from the windows, then live,
/// each once. Once a window no longer reaches back to the cut, the next
/// subscriber gets a snapshot of its own.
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
    // Never read: it holds the build past the rollover below.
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

    // Rank 0's window rolls past the cut: a third subscriber cannot join.
    for seq in 107..=170 {
        lab.publish(0, seq, &store_payload(seq as f64, &[-(seq as i64)], None))
            .await;
    }
    wait_relayed(&lab.relay, 2 + 200 + 7 + 64).await;
    assert!(
        lock(&lab.relay.shared).snapshot_build.strong_count() > 0,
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
        released = {
            let shared = lock(&lab.relay.shared);
            shared.state.copies_in_flight() == 0 && shared.snapshot_build.strong_count() == 0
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

/// A build whose every subscriber left before its first step stops there:
/// nothing copied, nothing kept, and it counts as abandoned.
#[tokio::test]
async fn a_build_nobody_waits_for_stops_before_its_first_step() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let pending = {
        let mut shared = lock(&lab.relay.shared);
        let (done, built) = watch::channel(None);
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::new(),
            generation: shared.generation,
            flush_generation: shared.flush_generation,
            timestamp: 0.0,
            built,
        });
        PendingCopy {
            shared: Arc::clone(&lab.relay.shared),
            copy: Some(shared.state.begin_snapshot()),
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
    assert_eq!(lock(&lab.relay.shared).state.copies_in_flight(), 0);
}

/// A build whose every subscriber left as its copy completed counts as abandoned too.
#[tokio::test]
async fn a_build_whose_subscribers_leave_as_its_copy_completes_counts_as_abandoned() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let (build, pending) = {
        let mut shared = lock(&lab.relay.shared);
        let (done, built) = watch::channel(None);
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::new(),
            generation: shared.generation,
            flush_generation: shared.flush_generation,
            timestamp: 0.0,
            built,
        });
        let pending = PendingCopy {
            shared: Arc::clone(&lab.relay.shared),
            copy: Some(shared.state.begin_snapshot()),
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
    assert_eq!(lock(&lab.relay.shared).state.copies_in_flight(), 0);
}

/// A snapshot build that panics ends the subscriber waiting for it with
/// INTERNAL naming the panic, keeps nothing in the state and counts as
/// failed; it is not joined, so the next subscriber from zero gets its own.
#[tokio::test]
async fn a_snapshot_build_that_panics_ends_its_subscribers_and_is_not_joined() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let (build, pending) = {
        let mut shared = lock(&lab.relay.shared);
        let (done, built) = watch::channel(None);
        let cut = RankCut {
            through: 100,
            unknown_before: 0,
        };
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::from([(Some(0), cut), (Some(1), cut)]),
            generation: shared.generation,
            flush_generation: shared.flush_generation,
            timestamp: 0.0,
            built,
        });
        shared.snapshot_build = Arc::downgrade(&build);
        let pending = PendingCopy {
            shared: Arc::clone(&lab.relay.shared),
            copy: Some(shared.state.begin_snapshot()),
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
    // Never polled: it keeps the failed build alive, so the next subscriber finds it.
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
    assert_eq!(lock(&lab.relay.shared).state.copies_in_flight(), 0);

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

/// A rank whose unknown count settled since the cut (a start replay was
/// still relaying at it) leaves the build unjoinable: a joiner would be told
/// the count of the cut.
#[tokio::test]
async fn a_rank_whose_unknown_count_settled_since_the_cut_starts_a_new_snapshot() {
    let mut lab = start_rank_lab(2, 50).await;
    lab.prime_then_preload(ranked_batches(2, 100, 4)).await;
    // Never read: it holds the build.
    let held = lab.subscribe(0).expect("a snapshot");
    {
        let mut shared = lock(&lab.relay.shared);
        shared.ranks[0].unknown_before = 7;
        shared.ranks[0].cleared = false;
    }
    let _fresh = lab.subscribe(0).expect("a snapshot of its own");
    assert_eq!(lab.relay.counts().snapshots_built, 2);
    drop(held);
}

/// A rank that restarted since the cut leaves the build in flight
/// unjoinable even once its new incarnation passes the old cut: the next
/// subscriber from zero gets a snapshot of its own, cut at the new cursor.
#[tokio::test]
async fn a_restart_since_the_cut_starts_a_new_snapshot() {
    let lab = start_rank_lab(2, 50).await;
    lab.relay.preload(ranked_batches(2, 100, 4));
    let _first = lab.subscribe(0).expect("a snapshot");
    lock(&lab.relay.shared).restart_rank(1, Some(1));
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

/// A snapshot subscriber that falls behind the live channel is refilled
/// from each rank's window after the cut its snapshot carried, each batch
/// once.
#[tokio::test]
async fn a_snapshot_subscriber_that_falls_behind_is_refilled_from_its_cut() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let lab = start_rank_lab(2, 50).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));
    lab.relay.preload(ranked_batches(2, 100, 4));
    let mut stream = lab.subscribe(0).expect("a snapshot");
    for batch in ranked_batches(2, 110, 1).skip(200) {
        lab.relay.preload([batch.clone()]);
        let receivers = lab.relay.live.receiver_count();
        let _ = lab
            .relay
            .live
            .send(Live::Batch(Arc::new(LiveBatch::new(batch, receivers))));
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
                let started = Instant::now();
                drop(lock(&shared));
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

/// The normalizer's counters ride on the relay: readable after every
/// relayed batch and logged with the relay's own counts, so a live run
/// shows what was forwarded, dropped by reason and, with the engine-hash
/// check on, verified.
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

/// Before the stream has sent a batch there is no sequence a heartbeat
/// could repeat, so a quiet publisher at the start gets none for a
/// subscriber that did not ask for records before the first batch: a
/// gateway that predates the load field would take the publisher's
/// first batch for a duplicate of a heartbeat numbered 0. The first real
/// batch opens the heartbeats.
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

/// A subscriber that asks for records before the publisher's first batch
/// (every gateway that knows `load_only`) hears from the relay from the
/// subscription on: a `load_only` batch numbered 0 within a tick, one
/// for each change of the record after it (a frozen engine's growing
/// silence is such a change) and the heartbeats between; the publisher's
/// first batch is then relayed as itself, not skipped as a repeat of
/// their number, and the heartbeats repeat its sequence from there.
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
    // The record moves: a batch numbered 0 still carries it (heartbeats of
    // the unchanged record may come first). Every heartbeat carries the
    // record of its moment, so a stale one fails at the deadline instead of
    // leaving the case waiting.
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
    // The publisher's first batch is relayed as itself, and the
    // heartbeats repeat its sequence.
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

/// Input capacity appearance/expiry is immediate; small sample noise is not a push.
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

/// One replay reply to the requester `identity`, as vLLM frames it.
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
        // The buffer runs far past the gap, with no end marker in sight;
        // sends after the pager hung up may fail.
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
        // A batch every 20 ms, under the idle silence, for far longer than the
        // budget.
        for sequence in 0..500u64 {
            if router
                .send(replay_reply(&frames[0], sequence))
                .await
                .is_err()
            {
                // The pager hung up (a stall ended its page): stay up, as
                // the engine does, while it asks again.
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        std::future::pending::<()>().await;
    };
    let started = Instant::now();
    // A 100 ms timeout: a 400 ms budget over every page.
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

/// The start replay pages on to the engine's newest batch while the live
/// socket is not read: the live copies of what it relayed, queued on the
/// socket meanwhile, are duplicates, not a publisher restart, the counter's
/// first batches 0 and 1 included.
#[tokio::test]
async fn live_batches_queued_while_the_start_replay_pages_are_not_a_restart() {
    let mut lab = start_lab_unanswered(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    // The SUB joined before the start replay asked.
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, batch2.clone()), (1, batch2.clone())])
        .await;
    let request = lab.replay_requested(1).await;
    // The engine publishes while page two is pending: the live copies queue.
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

/// The engine's buffer rolls between two start replay pages while the live
/// socket queues what it publishes: page two starts past where page one
/// stopped. The start replay stops before the roll rather than mark the
/// skipped sequences lost, so their queued live batches carry on from page
/// one's end instead of reading as a regression under a cursor past them.
#[tokio::test]
async fn a_buffer_that_rolls_between_start_replay_pages_ends_the_start_replay_before_the_roll() {
    let logs = captured_logs();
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

/// The same roll between start replay pages with nothing queued live: the
/// next live batch fills what the start replay left as its gap, and loses
/// what the engine's buffer no longer holds.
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

/// The engine restarts between two start replay pages: page two is the new
/// engine's. Its live batches 0 and 1, queued meanwhile, carry other payloads
/// than the old engine's replayed 0 and 1, so they restart the rank rather
/// than pass for their echo.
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
    // Page two's anchor at sequence 1 has a different payload digest from page
    // one's tail, so the relay restarts the rank immediately without combining
    // the two incarnations and then relays the five queued live batches.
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

/// The engine restarts between two start replay pages and SUB misses the new
/// publisher's batches 0 and 1: page two asks from the overlapping anchor (1),
/// sees a different payload digest, discards the old prefix immediately without
/// combining incarnations, and re-primes cleanly from 0.
#[tokio::test]
async fn a_restart_between_start_replay_pages_without_live_prefix_is_detected() {
    let mut lab = start_lab_unanswered(100, true).await;
    let old = store_payload(1.0, &[-1], None);
    let new = |seq: u64| store_payload(100.0 + seq as f64, &[-(seq as i64) - 10], None);
    let request = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    lab.send_truncated_replay(&request, &[(0, old.clone()), (1, old.clone())])
        .await;
    // Page two overlaps sequence 1; the restarted publisher returns new(1..=4)
    // and SUB delivers nothing for 0..=1.
    let request = lab.replay_requested(1).await;
    lab.send_replay(
        &request,
        &[(1, new(1)), (2, new(2)), (3, new(3)), (4, new(4))],
    )
    .await;
    // The digest mismatch restarts the rank and re-primes from 0.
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
    // History from 0 must contain only the new incarnation's five batches
    // (none from old -1).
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

/// A start replay ended at a roll whose last page closed on the engine's end
/// marker: the page was not taken, so the start is not reported complete,
/// whether the replay reached back to the publisher's start (the summary at
/// INFO) or not (at WARN).
#[tokio::test]
async fn a_start_replay_ended_at_a_roll_is_not_reported_complete() {
    for (first, level) in [(0, "INFO"), (5, "WARN")] {
        let line = primed_line_after_a_roll(first).await;
        assert!(line.contains(level), "{line}");
        assert!(line.contains("complete=false"), "{line}");
    }
}

/// [`testing::thread_logs`] keeps a line that another thread, with no
/// subscriber, reached first. Runs in a process of its own: a parallel test's
/// live dispatcher (the process-wide capture's included) would stand in for
/// the helper's second one and hide its loss.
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

/// The start replay's primed summary when page one brings `first` and
/// `first + 1`, and page two, under the end marker, starts two past where
/// page one stopped. Read at INFO on this thread, so the summary's level does not
/// decide whether the line is seen.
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

/// A snapshot taken while the start replay waits for its next page reads
/// the stretch the replay no longer reaches as unknown, already.
#[tokio::test]
async fn a_snapshot_between_start_replay_pages_knows_what_the_replay_lacks() {
    let mut lab = start_lab(100, true).await;
    let batch2 = golden::bytes(golden::BATCH2);
    let request = lab.publish_until_replay_requested(9, &batch2, 0).await;
    lab.send_truncated_replay(&request, &[(5, batch2.clone()), (6, batch2.clone())])
        .await;
    let request = lab.replay_requested(7).await;
    // Page one is relayed; page two is not answered yet.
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

/// A gap's page that skips past the gap's end mid-burst lost the rest of the
/// gap at the mark, not to a buffer that rolled: the next page asks from the
/// first missing sequence.
#[tokio::test]
async fn a_gap_page_that_skips_past_the_gaps_end_mid_burst_is_asked_again() {
    // A skip within the gap, then past its end; and a skip straight past
    // its end from the gap's first batch.
    assert_eq!(
        gap_pages_after_a_skip(2, 9, &[2, 3, 20], 4).await,
        vec![vec![2, 3], (4..=9).collect::<Vec<u64>>()]
    );
    assert_eq!(
        gap_pages_after_a_skip(2, 4, &[2, 5], 3).await,
        vec![vec![2], vec![3, 4]]
    );
}

/// The pages of a gap `from..=until`'s replay whose first page answers
/// `first` and whose second, which must ask from `again`, answers the rest
/// of the gap.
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

/// A gap's replay whose buffer already rolled past the whole gap answers at
/// once with a batch past the gap's end: the replay ends without a batch,
/// but the engine answered, so no early-end warning blames its silence.
#[tokio::test]
async fn a_gap_the_buffer_rolled_past_ends_the_replay_without_a_silence_warning() {
    let logs = captured_logs();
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
    let logs = captured_logs();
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
        // Silence: the page ends at the mark it never reached, so the pager
        // asks again, and gets a reply it cannot read.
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
    // One warning, carrying both the stop and the page's error.
    let lines = logs.lines_containing(&endpoint);
    assert_eq!(lines.len(), 1, "one warning line: {lines:?}");
    assert!(
        lines[0].contains("page failure") && lines[0].contains("malformed replay reply"),
        "{}",
        lines[0]
    );
}

/// Handshake-reported per-rank `kv_events_config` entries preserve distinct
/// remote host endpoints without re-offsetting ports, resolve local bind
/// wildcards on same-host transports to loopback (IPv4 and IPv6), sort by
/// rank, and skip disabled or non-ZMQ entries.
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

    // Same-host transport: out-of-order engines with IPv4 and IPv6 wildcards
    // and distinct per-rank topics preserve each rank's own topic.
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

    // Cross-host transport with concrete node IPs (IPv4 and IPv6) and distinct
    // per-rank topics succeeds and preserves each rank's topic.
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

    // Engines without any enabled ZMQ publisher yield NoneReported.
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

    // Partial subset reporting (only some ranks enabled) returns Unroutable so
    // a half-blind relay is never installed.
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

    // Duplicate resolved endpoints (or replay endpoints) across distinct DP
    // ranks return Unroutable so one publisher is never subscribed twice.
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

/// On cross-host `tcp://` transport, any wildcard, loopback, or node-local
/// KV-event endpoint (or replay endpoint) returns `Unroutable` so the servicer
/// never installs a partial or loopback-rewritten relay that skews cache-aware
/// routing toward the leader node. Loopback `tcp://` still accepts explicit
/// loopback ports while refusing multi-rank wildcards.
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
        // Rank 0 has a valid node IP; rank 1 reports an unroutable endpoint.
        let engines = vec![
            engine(0, "tcp://10.0.0.1:41001", None),
            engine(1, bad_endpoint, None),
        ];
        assert_eq!(
            sources_from_engines(&engines, EndpointLocality::CrossHostTcp),
            HandshakeKvSources::Unroutable,
            "expected cross-host tcp to reject endpoint {bad_endpoint}"
        );

        // Same check when the unroutable address sits in `replay_endpoint`.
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

    // LoopbackTcp with multiple ranks allows explicit loopback endpoints...
    let loopback_explicit = vec![
        engine(0, "tcp://127.0.0.1:41001", None),
        engine(1, "tcp://127.0.0.1:41002", None),
    ];
    assert!(matches!(
        sources_from_engines(&loopback_explicit, EndpointLocality::LoopbackTcp),
        HandshakeKvSources::Ready { sources } if sources.len() == 2
    ));

    // ...and refuses multi-rank wildcards.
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

    // Single-rank LoopbackTcp still resolves a wildcard to loopback.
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

/// When connected engines omit `kv_events_config` at handshake, falling back
/// to `KvEventRelay::for_publisher` is refused for cross-host multi-rank
/// launches, cross-host single-rank wildcard/loopback/node-local endpoints,
/// and any ephemeral port `0` endpoint (such as `tcp://*:0`) on `endpoint` or
/// `replay_endpoint`.
#[test]
fn fallback_refusal_reason_guards_unroutable_and_ephemeral_port_zero_endpoints() {
    // Cross-host multi-rank always refuses single-host port-offsetting.
    assert!(
        fallback_refusal_reason("tcp://10.0.0.5:5557", "", EndpointLocality::CrossHostTcp, 2,)
            .is_some()
    );

    // Cross-host single-rank refuses wildcard, loopback, node-local, and port 0.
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

    // Cross-host single-rank with concrete reachable endpoint may fall back.
    assert!(fallback_refusal_reason(
        "tcp://10.0.0.5:5557",
        "tcp://10.0.0.5:6557",
        EndpointLocality::CrossHostTcp,
        1,
    )
    .is_none());

    // Port 0 on endpoint or replay_endpoint is refused on every locality.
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

    // LoopbackTcp with fixed loopback ports may still fall back.
    assert!(fallback_refusal_reason(
        "tcp://127.0.0.1:5557",
        "tcp://127.0.0.1:6557",
        EndpointLocality::LoopbackTcp,
        2,
    )
    .is_none());
    // LoopbackTcp with multiple ranks refuses wildcard fallback.
    assert!(
        fallback_refusal_reason("tcp://*:5557", "", EndpointLocality::LoopbackTcp, 2).is_some()
    );
}

/// A residency-agent (`ownership: "kvcr"`) `AllBlocksCleared` is dropped by the
/// normalizer and must not count as an engine startup clear that skips start
/// replay.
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

/// A lagged subscriber must receive `DATA_LOSS` across a publisher restart even
/// when the new incarnation has already filled history past the subscriber's
/// last sent sequence.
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

    // Publisher restarts at 0 and publishes 1..=3, overflowing the 2-slot live
    // channel past Live::Restart and covering the subscriber's old sent=2.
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

/// Leading residency-agent (`ownership: "kvcr"`) events must not mask a
/// subsequent unowned `AllBlocksCleared` when checking for a startup-clear
/// restart at the cursor's sequence.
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

/// A `Live::Restart` broadcast whose generation is at or below the
/// subscriber's own generation predates the subscription and must be ignored.
#[tokio::test]
async fn stale_restart_broadcast_does_not_end_newer_subscriber() {
    let mut lab = start_lab(100, false).await;
    lab.prime().await;
    lab.publish(1, &store_payload(1.0, &[10], None)).await;
    wait_relayed(&lab.relay, 2).await;

    // Trigger a restart so the relay advances to generation 1.
    lab.publish(0, &store_payload(2.0, &[20], None)).await;
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);

    let mut stream = lab.subscribe(0).expect("new incarnation");
    assert_eq!(read(&mut stream).await.sequence_number, 0);

    // Delayed broadcast from generation 1 (the restart already reflected in
    // this subscription) must not end the stream.
    let _ = lab.relay.live.send(Live::Restart { generation: 1 });
    lab.publish(1, &store_payload(3.0, &[21], Some(20))).await;
    assert_eq!(read(&mut stream).await.sequence_number, 1);

    // A restart for a newer generation still ends the stream with DATA_LOSS.
    let _ = lab.relay.live.send(Live::Restart { generation: 2 });
    assert_eq!(read_error(&mut stream).await.code(), tonic::Code::DataLoss);
}

/// An owned `AllBlocksCleared` (even after a leading residency-agent event)
/// at the cursor's sequence must be treated as a duplicate, not a publisher
/// restart, matching the gateway cursor's unowned-clear rule.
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

/// Leading owned `AllBlocksCleared` events must not mask a subsequent unowned
/// `AllBlocksCleared` when checking for a startup-clear restart at the cursor's
/// sequence.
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

/// `clear_cache` clears every rank, stays idempotent while idle, and keeps sequence order.
#[tokio::test]
async fn clear_cache_clears_all_ranks_is_idempotent_and_continues_live() {
    let mut lab = start_rank_lab(2, 100).await;
    let mut stream = lab.subscribe(0).expect("live");
    lab.relay.clear_cache();
    assert!(
        timeout(Duration::from_millis(50), stream.next())
            .await
            .is_err(),
        "no clear before any batch was relayed"
    );

    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[10], None)).await;
    lab.publish(0, 2, &store_payload(2.0, &[20], Some(10)))
        .await;
    lab.publish(1, 1, &store_payload(1.0, &[100], None)).await;
    wait_relayed(&lab.relay, 5).await;
    assert_eq!(tagged(&mut stream, 5).await.len(), 5);
    assert_eq!(lab.relay.live_ranks(), 2);

    lab.relay.clear_cache();
    assert_eq!(lab.relay.live_ranks(), 0);
    let first = read(&mut stream).await;
    let second = read(&mut stream).await;
    assert_eq!((first.dp_rank, first.sequence_number), (Some(0), 2));
    assert_eq!(first.snapshot, None);
    assert!(is_cleared(&first.events[0]));
    assert_eq!((second.dp_rank, second.sequence_number), (Some(1), 1));
    assert_eq!(second.snapshot, None);
    assert!(is_cleared(&second.events[0]));

    lab.relay.clear_cache();
    assert!(
        timeout(Duration::from_millis(50), stream.next())
            .await
            .is_err(),
        "a repeated flush while idle emits nothing"
    );

    lab.publish(0, 3, &store_payload(3.0, &[30], None)).await;
    lab.publish(1, 2, &store_payload(2.0, &[101], None)).await;
    let mut live = tagged(&mut stream, 2).await;
    live.sort_unstable();
    assert_eq!(live, vec![(Some(0), 3), (Some(1), 2)]);
}

/// Pre-flush resume cursors return `OUT_OF_RANGE` and lagged streams return `DATA_LOSS`.
#[tokio::test]
async fn clear_cache_rejects_pre_flush_cursors_and_lagged_subscribers_across_flush() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(4));
    let mut lab = start_rank_lab(1, 100).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[10], None)).await;
    wait_relayed(&lab.relay, 2).await;
    let mut lagged = lab.subscribe(0).expect("live");
    assert_eq!(tagged(&mut lagged, 2).await.len(), 2);

    lab.relay.clear_cache();
    for seq in 2..=6 {
        lab.publish(0, seq, &store_payload(seq as f64, &[seq as i64 * 10], None))
            .await;
    }
    wait_relayed(&lab.relay, 7).await;

    let err = lab
        .subscribe(1)
        .err()
        .expect("cursor at flush sequence is refused");
    assert_eq!(err.code(), tonic::Code::OutOfRange);

    let mut resumed = lab.subscribe(2).expect("post-flush cursor resumes");
    assert_eq!(
        tagged(&mut resumed, 4).await,
        vec![(Some(0), 3), (Some(0), 4), (Some(0), 5), (Some(0), 6)]
    );

    let status = read_error(&mut lagged).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
}

/// A delayed gap replay and the live batch held behind it must not repopulate
/// the relay when a cache flush confirms while the replay is in flight.
#[tokio::test]
async fn clear_cache_drops_delayed_gap_replay_and_held_live_batch_across_flush() {
    let mut lab = start_lab(100, true).await;
    lab.prime().await;
    lab.publish(1, &store_payload(1.0, &[10], None)).await;
    wait_relayed(&lab.relay, 2).await;
    let mut stream = lab.subscribe(0).expect("live");
    assert_eq!(
        tagged(&mut stream, 2).await,
        vec![(Some(0), 0), (Some(0), 1)]
    );

    // Live batch 4 opens a gap for 2..=3; hold the replay response across a flush.
    let frames = lab
        .publish_until_replay_requested(4, &store_payload(4.0, &[40], None), 2)
        .await;
    lab.relay.clear_cache();
    assert_eq!(lab.relay.live_ranks(), 0);
    let clear = read(&mut stream).await;
    assert_eq!((clear.dp_rank, clear.sequence_number), (Some(0), 1));
    assert!(is_cleared(&clear.events[0]));

    lab.send_replay(
        &frames,
        &[
            (2, store_payload(2.0, &[20], None)),
            (3, store_payload(3.0, &[30], None)),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 5).await;

    assert_eq!(
        lab.relay.live_ranks(),
        0,
        "delayed pre-flush replay and held live batch must not repopulate live state"
    );
    let mut after = lab.subscribe(0).expect("post-flush snapshot");
    let snap = read(&mut after).await;
    assert_eq!(snap.sequence_number, 4);
    assert_eq!(snap.snapshot.expect("snapshot").blocks, 0);
    assert!(stored_hashes(&snap).is_empty());

    let err = lab
        .subscribe(1)
        .err()
        .expect("cursor at flush point is refused");
    assert_eq!(err.code(), tonic::Code::OutOfRange);
    let _resumed = lab
        .subscribe(4)
        .expect("cursor past flush point resumes from recorded empty history");

    lab.publish(5, &store_payload(5.0, &[50], None)).await;
    wait_relayed(&lab.relay, 6).await;
    assert_eq!(lab.relay.live_ranks(), 1);
    let post = read(&mut after).await;
    assert_eq!(post.sequence_number, 5);
    assert_eq!(stored_hashes(&post), vec![(None, vec![50])]);
}

/// A flush confirmed while a rank is still unprimed must abort a pending start
/// replay without populating pre-flush blocks, and a later non-clearing live
/// batch's `recover_start` replay must still discard those pre-flush sequences.
#[tokio::test]
async fn clear_cache_drops_unprimed_replay_delayed_across_flush() {
    let mut lab = start_lab_unanswered(100, true).await;
    let frames = lab.replay_requested(0).await;

    lab.relay.clear_cache();
    lab.send_replay(
        &frames,
        &[
            (0, store_payload(0.0, &[10], None)),
            (1, store_payload(1.0, &[20], Some(10))),
        ],
    )
    .await;

    let err = lab
        .subscribe(1)
        .err()
        .expect("cursor at flushed pre-prime batch is refused");
    assert_eq!(err.code(), tonic::Code::OutOfRange);

    let start_frames = lab
        .publish_until_replay_requested(2, &store_payload(2.0, &[30], None), 0)
        .await;
    lab.send_replay(
        &start_frames,
        &[
            (0, store_payload(0.0, &[10], None)),
            (1, store_payload(1.0, &[20], Some(10))),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.live_ranks(), 1);

    let mut sub = lab.subscribe(0).expect("subscribe from zero");
    let mut hashes = Vec::new();
    for expected_seq in 0..=2 {
        let batch = read(&mut sub).await;
        assert_eq!(batch.sequence_number, expected_seq);
        for (_, h) in stored_hashes(&batch) {
            hashes.extend(h);
        }
    }
    assert_eq!(
        hashes,
        vec![30],
        "pre-flush sequences replayed during recover_start must not repopulate live state"
    );
}

/// Synthetic clear resets the publisher's normalizer block metadata without
/// dropping cumulative counters, so re-storing the same block after a flush is
/// not counted as a duplicate.
#[tokio::test]
async fn clear_cache_resets_normalizer_block_metadata_without_losing_counts() {
    let mut lab = start_rank_lab(1, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[42], None)).await;
    wait_relayed(&lab.relay, 2).await;
    let forwarded_before = lab.relay.wire_counts().forwarded_stored;
    assert_eq!(lab.relay.wire_counts().duplicate_stores, 0);

    lab.relay.clear_cache();
    lab.publish(0, 2, &store_payload(2.0, &[42], None)).await;
    wait_relayed(&lab.relay, 3).await;

    let wire = lab.relay.wire_counts();
    assert_eq!(
        wire.duplicate_stores, 0,
        "re-storing a block after clear_cache must not count as a duplicate"
    );
    assert_eq!(wire.forwarded_stored, forwarded_before + 1);
}

/// A cache flush invalidates pre-flush snapshot builds without inflating the
/// publisher restart incarnation reported on the next real restart.
#[tokio::test]
async fn clear_cache_does_not_inflate_publisher_restart_incarnation() {
    let mut lab = start_rank_lab(1, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[10], None)).await;
    lab.publish(0, 2, &store_payload(2.0, &[20], Some(10)))
        .await;
    wait_relayed(&lab.relay, 3).await;

    let mut live = lab.subscribe(0).expect("live");
    assert_eq!(tagged(&mut live, 3).await.len(), 3);

    lab.relay.clear_cache();
    let cleared = read(&mut live).await;
    assert!(is_cleared(&cleared.events[0]));

    // Real publisher restart: sequence counter jumps back to 0.
    lab.publish(0, 0, &store_payload(3.0, &[30], None)).await;
    let status = read_error(&mut live).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert!(
        status.message().contains("incarnation 1"),
        "flush must not inflate restart incarnation: {}",
        status.message()
    );
}

/// Two subscribers from zero after a flush share the zero-block snapshot build
/// without rebuilding while history remains empty.
#[tokio::test]
async fn clear_cache_shares_zero_block_snapshot_across_post_flush_subscribers() {
    let mut lab = start_rank_lab(1, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[10], None)).await;
    wait_relayed(&lab.relay, 2).await;

    lab.relay.clear_cache();

    let mut first = lab.subscribe(0).expect("first post-flush subscriber");
    let mut second = lab.subscribe(0).expect("second post-flush subscriber");
    let snap1 = read(&mut first).await;
    let snap2 = read(&mut second).await;
    assert_eq!(snap1.sequence_number, 1);
    assert_eq!(snap2.sequence_number, 1);
    assert_eq!(snap1.snapshot.expect("snap1").blocks, 0);
    assert_eq!(snap2.snapshot.expect("snap2").blocks, 0);
    assert_eq!(lab.relay.counts().snapshots_built, 1);
}

/// A cache flush confirming while a live batch is being decoded must discard
/// that pre-flush batch instead of capturing the post-flush epoch afterward.
#[tokio::test]
async fn clear_cache_drops_live_batch_flushed_during_decode() {
    let mut lab = start_rank_lab(1, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[10], None)).await;
    wait_relayed(&lab.relay, 2).await;

    let relay = Arc::clone(&lab.relay);
    lab.relay.set_on_live_decode(move |seq| {
        if seq == 2 {
            relay.clear_cache();
        }
    });

    lab.publish(0, 2, &store_payload(2.0, &[20], Some(10)))
        .await;
    wait_relayed(&lab.relay, 3).await;

    assert_eq!(
        lab.relay.live_ranks(),
        0,
        "live batch decoded across a flush must not repopulate live state"
    );

    lab.publish(0, 3, &store_payload(3.0, &[30], None)).await;
    wait_relayed(&lab.relay, 4).await;
    assert_eq!(lab.relay.live_ranks(), 1);
}

/// Two flushes before a lazy-started relay primes: flush A produced
/// `[AllBlocksCleared, Store(X)]`, then flush B succeeded while idle. Start
/// replay must not treat flush A's clear as post-flush B and resurrect X.
#[tokio::test]
async fn clear_cache_unprimed_two_flushes_drops_earlier_clear_blocks() {
    let mut publisher = PubSocket::new();
    let endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("publisher binds")
        .to_string();
    let mut router = RouterSocket::new();
    let replay_endpoint = router
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("router binds")
        .to_string();
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint,
            replay_endpoint: Some(replay_endpoint),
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
    // Flush A, then engine step [AllBlocksCleared, Store(20)], then flush B while idle.
    relay.clear_rank(0);
    relay.clear_rank(0);
    relay.start();
    for _ in 0..250 {
        if relay.subscribed() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(relay.subscribed());
    let mut lab = Lab {
        publisher,
        router: Some(router),
        relay,
    };

    assert_eq!(
        lab.relay.live_ranks(),
        0,
        "unprimed flush skips startup replay while idle"
    );
    assert_eq!(
        lab.subscribe(1)
            .err()
            .expect("pre-flush cursor is refused")
            .code(),
        tonic::Code::OutOfRange
    );

    let clear_a_and_store = rmp_serde::to_vec_named(&serde_json::json!([1.0, [
        {"type": "AllBlocksCleared"},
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
    let frames = lab
        .publish_until_replay_requested(3, &store_payload(3.0, &[40], None), 0)
        .await;
    lab.send_replay(
        &frames,
        &[
            (0, store_payload(0.0, &[10], None)),
            (1, clear_a_and_store),
            (2, store_payload(2.0, &[30], Some(20))),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 4).await;

    assert_eq!(lab.relay.live_ranks(), 1);
    let mut sub = lab.subscribe(0).expect("subscribe from zero");
    let mut hashes = Vec::new();
    for expected_seq in 0..=3 {
        let batch = read(&mut sub).await;
        assert_eq!(batch.sequence_number, expected_seq);
        for (_, h) in stored_hashes(&batch) {
            hashes.extend(h);
        }
    }
    assert_eq!(
        hashes,
        vec![40],
        "flush A's replayed AllBlocksCleared must not resurrect blocks wiped by flush B"
    );
}

/// A residency-agent (`ownership: "kvcr"`) `AllBlocksCleared` is dropped by the
/// normalizer and must never end pre-flush suppression during start replay.
#[tokio::test]
async fn clear_cache_unprimed_replay_ignores_kvcr_clear() {
    let mut publisher = PubSocket::new();
    let endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("publisher binds")
        .to_string();
    let mut router = RouterSocket::new();
    let replay_endpoint = router
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("router binds")
        .to_string();
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint,
            replay_endpoint: Some(replay_endpoint),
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
    relay.clear_cache();
    relay.start();
    for _ in 0..250 {
        if relay.subscribed() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(relay.subscribed());
    let mut lab = Lab {
        publisher,
        router: Some(router),
        relay,
    };

    let kvcr_clear_and_store = rmp_serde::to_vec_named(&serde_json::json!([1.0, [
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
    let frames = lab
        .publish_until_replay_requested(3, &store_payload(3.0, &[40], None), 0)
        .await;
    lab.send_replay(
        &frames,
        &[
            (0, store_payload(0.0, &[10], None)),
            (1, kvcr_clear_and_store),
            (2, store_payload(2.0, &[30], Some(20))),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 4).await;

    let mut sub = lab.subscribe(0).expect("subscribe from zero");
    let mut hashes = Vec::new();
    for expected_seq in 0..=3 {
        let batch = read(&mut sub).await;
        assert_eq!(batch.sequence_number, expected_seq);
        for (_, h) in stored_hashes(&batch) {
            hashes.extend(h);
        }
    }
    assert_eq!(
        hashes,
        vec![40],
        "kvcr AllBlocksCleared must not admit pre-flush stores during start replay"
    );
}

/// Empty batches recorded in history after a publisher restart and flush must
/// not let a lagged subscriber refill across incarnations instead of getting
/// DATA_LOSS.
#[tokio::test]
async fn clear_cache_lag_refill_rejects_restart_across_flushed_empty_history() {
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(2));
    let mut lab = start_lab(100, true).await;
    LIVE_CHANNEL_FOR_TEST.with(|capacity| capacity.set(LIVE_CHANNEL));

    lab.prime().await;
    lab.publish(1, &store_payload(1.0, &[10], None)).await;
    lab.publish(2, &store_payload(2.0, &[20], Some(10))).await;
    wait_relayed(&lab.relay, 3).await;

    let mut live = lab.subscribe(0).expect("live");
    assert_eq!(read(&mut live).await.sequence_number, 0);
    assert_eq!(read(&mut live).await.sequence_number, 1);
    assert_eq!(read(&mut live).await.sequence_number, 2);

    // Publisher restarts at 0, then jumps to 3 while recovering 1..=2.
    lab.publish(0, &store_payload(3.0, &[30], None)).await;
    wait_relayed(&lab.relay, 4).await;
    lab.publish(3, &store_payload(4.0, &[40], Some(30))).await;
    let frames = lab.replay_requested(1).await;

    // Flush at cursor 0 of the new incarnation; empty batches 1..=3 overflow
    // the 2-slot live channel past both Restart and Cleared.
    lab.relay.clear_cache();
    lab.send_replay(
        &frames,
        &[
            (1, store_payload(3.1, &[31], None)),
            (2, store_payload(3.2, &[32], None)),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 7).await;

    let status = read_error(&mut live).await;
    assert_eq!(
        status.code(),
        tonic::Code::DataLoss,
        "lag refill across publisher restart + flushed empty history must return DATA_LOSS"
    );
}

/// A flush confirming while a restart batch is being decoded must still restart
/// the incarnation while discarding the pre-flush stores of that batch.
#[tokio::test]
async fn clear_cache_drops_restart_batch_flushed_during_decode() {
    let mut lab = start_rank_lab(1, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[10], None)).await;
    lab.publish(0, 2, &store_payload(2.0, &[20], Some(10)))
        .await;
    wait_relayed(&lab.relay, 3).await;

    let mut live = lab.subscribe(0).expect("live");
    assert_eq!(tagged(&mut live, 3).await.len(), 3);

    let relay = Arc::clone(&lab.relay);
    lab.relay.set_on_live_decode(move |seq| {
        if seq == 0 {
            relay.clear_cache();
        }
    });

    // Restart counter back to 0 while clear_cache confirms during decode.
    lab.publish(0, 0, &store_payload(3.0, &[99], None)).await;
    wait_relayed(&lab.relay, 4).await;

    let clear = read(&mut live).await;
    assert!(is_cleared(&clear.events[0]));
    let status = read_error(&mut live).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    assert_eq!(
        lab.relay.live_ranks(),
        0,
        "restart batch flushed during decode must not admit pre-flush stores"
    );
}

/// When an unprimed flush confirms while startup replay is pending and the
/// engine publishes a fresh post-reset `[AllBlocksCleared, Store(X)]` on both
/// replay and live PUB, the startup replay must not discard it into
/// `replayed_ahead` and drop its live copy as a duplicate.
#[tokio::test]
async fn clear_cache_unprimed_pending_replay_preserves_post_flush_live_store() {
    let mut lab = start_lab_unanswered(100, true).await;
    let frames = lab.replay_requested(0).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut live = lab.subscribe(0).expect("live");

    let clear_and_store = rmp_serde::to_vec_named(&serde_json::json!([1.0, [
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [99],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");

    lab.relay.clear_cache();
    lab.publish(1, &clear_and_store).await;
    lab.send_replay(
        &frames,
        &[
            (0, store_payload(0.0, &[10], None)),
            (1, clear_and_store.clone()),
        ],
    )
    .await;
    wait_relayed(&lab.relay, 1).await;

    assert_eq!(lab.relay.counts().publisher_restarts, 0);
    assert_eq!(
        lab.relay.live_ranks(),
        1,
        "fresh post-flush store arriving on replay and live SUB must not be dropped"
    );
    let batch = read(&mut live).await;
    assert_eq!(batch.sequence_number, 1);
    assert!(is_cleared(&batch.events[0]));
    assert_eq!(stored_hashes(&batch), vec![(None, vec![99])]);

    let mut snap_sub = lab.subscribe(0).expect("snapshot");
    let snap = read(&mut snap_sub).await;
    assert_eq!(stored_hashes(&snap), vec![(None, vec![99])]);
}

/// An unprimed flush before `start()` must not let startup replay discard a
/// fresh post-subscribe `[AllBlocksCleared, Store(X)]` that arrives on both
/// replay and live PUB.
#[tokio::test]
async fn clear_cache_unprimed_before_start_preserves_post_subscribe_store() {
    let mut publisher = PubSocket::new();
    let endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("publisher binds")
        .to_string();
    let mut router = RouterSocket::new();
    let replay_endpoint = router
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("router binds")
        .to_string();
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint,
            replay_endpoint: Some(replay_endpoint),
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
    relay.clear_rank(0);

    let clear_and_store = rmp_serde::to_vec_named(&serde_json::json!([1.0, [
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [99],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    let replay_clear = clear_and_store.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "the mock replay responder is aborted before the test returns"
    )]
    let replay_task = tokio::spawn(async move {
        if let Ok(Ok(request)) = timeout(Duration::from_secs(2), router.recv()).await {
            let frames = replay_request_frames(&request, 0);
            for (sequence, payload) in [
                (0u64, store_payload(0.0, &[10], None)),
                (1u64, replay_clear),
            ] {
                let mut reply = ZmqMessage::from(frames[0].clone());
                reply.push_back(Vec::new().into());
                reply.push_back(b"kv".to_vec().into());
                reply.push_back(sequence.to_be_bytes().to_vec().into());
                reply.push_back(payload.into());
                let _ = router.send(reply).await;
            }
            let mut end = ZmqMessage::from(frames[0].clone());
            end.push_back(Vec::new().into());
            end.push_back(b"kv".to_vec().into());
            end.push_back(END_SEQUENCE.to_vec().into());
            end.push_back(Vec::new().into());
            let _ = router.send(end).await;
        }
    });

    relay.start();
    for _ in 0..250 {
        if relay.subscribed() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(relay.subscribed());
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut lab = Lab {
        publisher,
        router: None,
        relay,
    };
    let mut live = lab.subscribe(0).expect("live");
    lab.publish(1, &clear_and_store).await;
    wait_relayed(&lab.relay, 1).await;
    replay_task.abort();

    assert_eq!(lab.relay.counts().publisher_restarts, 0);
    assert_eq!(
        lab.relay.live_ranks(),
        1,
        "post-subscribe store after an unprimed flush must not be discarded by startup replay"
    );
    let batch = read(&mut live).await;
    assert_eq!(batch.sequence_number, 1);
    assert_eq!(stored_hashes(&batch), vec![(None, vec![99])]);
}

/// A cache flush confirming between pages of `prime_from_replay` must stop
/// startup paging so a post-flush `[AllBlocksCleared, Store(X)]` on the next
/// page is not discarded into `replayed_ahead`, while any pre-flush gap before
/// it is discarded without resurrecting stale blocks.
#[tokio::test]
async fn clear_cache_mid_start_replay_pages_preserves_post_flush_live_store() {
    let mut lab = start_lab_unanswered(100, true).await;
    let req1 = lab.replay_requested(0).await;
    let mut live = lab.subscribe(0).expect("live");

    let payload0 = store_payload(0.0, &[10], None);
    lab.send_truncated_replay(&req1, &[(0, payload0.clone())])
        .await;
    wait_relayed(&lab.relay, 1).await;
    let b0 = read(&mut live).await;
    assert_eq!(b0.sequence_number, 0);

    let req2 = lab.replay_requested(0).await;
    lab.relay.clear_cache();
    let clear = read(&mut live).await;
    assert_eq!(clear.sequence_number, 0);
    assert!(is_cleared(&clear.events[0]));

    let clear_and_store = rmp_serde::to_vec_named(&serde_json::json!([2.0, [
        {"type": "AllBlocksCleared"},
        {
            "type": "BlockStored",
            "block_hashes": [99],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }
    ], 0]))
    .expect("encodes");
    let pre_flush_1 = store_payload(1.0, &[20], None);
    lab.publish(2, &clear_and_store).await;
    lab.send_replay(
        &req2,
        &[
            (0, payload0),
            (1, pre_flush_1.clone()),
            (2, clear_and_store.clone()),
        ],
    )
    .await;

    // Answer the gap replay for sequence 1 if the relay aborted page 2 and took
    // sequence 2 live.
    let router = lab.router.as_mut().expect("router");
    for _ in 0..250 {
        if lab.relay.counts().relayed >= 3 {
            break;
        }
        if let Ok(Ok(request)) = timeout(Duration::from_millis(20), router.recv()).await {
            let frames = replay_request_frames(&request, 1);
            let mut reply = ZmqMessage::from(frames[0].clone());
            reply.push_back(Vec::new().into());
            reply.push_back(b"kv".to_vec().into());
            reply.push_back(1u64.to_be_bytes().to_vec().into());
            reply.push_back(pre_flush_1.clone().into());
            router.send(reply).await.expect("send gap batch");
            let mut end = ZmqMessage::from(frames[0].clone());
            end.push_back(Vec::new().into());
            end.push_back(b"kv".to_vec().into());
            end.push_back(END_SEQUENCE.to_vec().into());
            end.push_back(Vec::new().into());
            router.send(end).await.expect("send gap end");
        }
    }
    assert_eq!(lab.relay.counts().relayed, 3);
    assert_eq!(lab.relay.counts().publisher_restarts, 0);
    assert_eq!(
        lab.relay.live_ranks(),
        1,
        "post-flush live store must survive a flush between start replay pages"
    );
    let b1 = read(&mut live).await;
    assert_eq!(b1.sequence_number, 1);
    assert!(
        b1.events.is_empty(),
        "pre-flush gap before live startup clear must stay empty"
    );
    let b2 = read(&mut live).await;
    assert_eq!(b2.sequence_number, 2);
    assert_eq!(stored_hashes(&b2), vec![(None, vec![99])]);

    let mut snap_sub = lab.subscribe(0).expect("snapshot");
    let snap = read(&mut snap_sub).await;
    assert_eq!(stored_hashes(&snap), vec![(None, vec![99])]);
}

/// An undecodable first batch after an idle flush must still synchronize the
/// normalizer so a repeated store is not counted as a duplicate.
#[tokio::test]
async fn clear_cache_undecodable_first_batch_still_resets_normalizer() {
    let mut lab = start_rank_lab(1, 100).await;
    lab.prime().await;
    lab.publish(0, 1, &store_payload(1.0, &[42], None)).await;
    wait_relayed(&lab.relay, 2).await;
    assert_eq!(lab.relay.wire_counts().duplicate_stores, 0);

    lab.relay.clear_cache();
    lab.publish(0, 2, b"not-valid-msgpack").await;
    wait_relayed(&lab.relay, 3).await;
    assert_eq!(lab.relay.counts().undecodable_batches, 1);

    lab.publish(0, 3, &store_payload(3.0, &[42], None)).await;
    wait_relayed(&lab.relay, 4).await;
    assert_eq!(
        lab.relay.wire_counts().duplicate_stores,
        0,
        "undecodable batch after idle flush must not skip normalizer clear_blocks"
    );
}
