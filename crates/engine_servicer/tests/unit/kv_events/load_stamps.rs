use std::sync::mpsc as std_mpsc;

use tokio::{runtime::Builder, sync::oneshot, time::Instant as TokioInstant};

use super::*;

const LIVE: &str = "inproc://stamps-live";
const REPLAY: &str = "inproc://stamps-replay";

/// An engine whose records state how long ago it last made progress.
struct SilentFor(Mutex<tokio::time::Instant>);

impl SilentFor {
    fn silence_ms(&self) -> u32 {
        let since = self.0.lock().expect("lock").elapsed();
        u32::try_from(since.as_millis()).expect("a short silence")
    }
}

impl LoadSource for SilentFor {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        Some(common::EngineLoad {
            running_requests: 1,
            engine_silence_ms: Some(self.silence_ms()),
            engine_reports_steps: Some(true),
            ..Default::default()
        })
    }

    fn note_engine_progress(&self) {
        *self.0.lock().expect("lock") = tokio::time::Instant::now();
    }
}

/// [`MpscZmqTransport`] whose replays the test feeds, in the order they are asked for.
struct FedTransport {
    inner: MpscZmqTransport,
    replays: Mutex<VecDeque<FrameRx>>,
}

impl ZmqFrameTransport for FedTransport {
    fn subscribe(
        &self,
        endpoint: &str,
        topic: &str,
    ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>> {
        self.inner.subscribe(endpoint, topic)
    }

    fn open_replay(
        &self,
        _endpoint: &str,
        _from: u64,
    ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        let rx = self.replays.lock().expect("lock").pop_front();
        Box::pin(async move {
            let rx = rx.ok_or("no replay left")?;
            Ok(Box::new(MpscReplayStream { rx }) as Box<dyn ReplayFrameStream>)
        })
    }
}

struct StampLab {
    relay: Arc<KvEventRelay>,
    engine: Arc<SilentFor>,
    live: FrameTx,
    gap_replay: FrameTx,
    stream: BoxStream<common::KvEventBatch>,
}

impl StampLab {
    /// A subscriber that has read batch 0 of a relay whose next replay waits for the test.
    async fn start(live_channel: usize) -> Self {
        let (start_replay, start_rx) = mpsc::unbounded_channel();
        start_replay.send(Ok(vllm_end_marker())).expect("open");
        let (gap_replay, gap_rx) = mpsc::unbounded_channel();
        let transport = FedTransport {
            inner: MpscZmqTransport::default(),
            replays: Mutex::new(VecDeque::from([start_rx, gap_rx])),
        };
        let live = transport.inner.add_live_channel(LIVE);
        let source = RankSource {
            rank: 0,
            endpoint: LIVE.into(),
            replay_endpoint: Some(REPLAY.into()),
            topic: None,
        };
        let mut cfg = RelayConfig::from_sources(vec![source], "kv");
        cfg.history_batches = 128;
        cfg.history_bytes = 1 << 20;
        let channel = LIVE_CHANNEL_FOR_TEST.with(|cell| cell.replace(live_channel));
        let relay = KvEventRelay::with_transport(cfg, None, Arc::new(transport));
        LIVE_CHANNEL_FOR_TEST.with(|cell| cell.set(channel));
        let engine = Arc::new(SilentFor(Mutex::new(tokio::time::Instant::now())));
        assert!(relay
            .load_source
            .set(Arc::clone(&engine) as Arc<dyn LoadSource>));
        relay.start();
        yield_settled().await;
        publish(&live, 0..=0);
        // A subscriber of an empty relay would have it ask for a replay again.
        yield_until("batch 0 relayed", || relay.counts().relayed == 1).await;
        let mut lab = Self {
            stream: relay
                .subscribe(common::SubscribeKvEventsRequest::default())
                .expect("subscribe"),
            relay,
            engine,
            live,
            gap_replay,
        };
        let first = lab.next().await;
        assert_eq!(
            (first.sequence_number, stated_silence(&first)),
            (0, Some(0))
        );
        lab
    }

    fn answer_gap(&self, sequences: RangeInclusive<u64>) {
        let payload = wire_batch_payload(1.0, serde_json::json!([]));
        for sequence in sequences {
            self.gap_replay
                .send(Ok(vllm_replay_frame(sequence, &payload)))
                .expect("the replay is open");
        }
    }

    async fn next(&mut self) -> common::KvEventBatch {
        read(&mut self.stream).await
    }

    /// Reads for `time`, in which only `load_only` records may come, each true when it is read;
    /// returns how long after the start each came and the silence it states.
    async fn records_for(&mut self, time: Duration) -> Vec<(Duration, u32)> {
        let start = tokio::time::Instant::now();
        let mut records = Vec::new();
        while let Ok(batch) = tokio::time::timeout_at(start + time, self.next()).await {
            assert!(load_only_marker(&batch), "{batch:?}");
            let stated = stated_silence(&batch).expect("a silence");
            assert_eq!(stated, self.engine.silence_ms());
            records.push((start.elapsed(), stated));
        }
        records
    }
}

fn publish(live: &FrameTx, sequences: RangeInclusive<u64>) {
    let payload = wire_batch_payload(1.0, serde_json::json!([]));
    for sequence in sequences {
        live.send(Ok(live_frame(b"kv", sequence, &payload)))
            .expect("the relay reads");
    }
}

fn stated_silence(batch: &common::KvEventBatch) -> Option<u32> {
    batch.load.as_ref()?.engine_silence_ms
}

#[tokio::test(start_paused = true)]
async fn load_records_state_the_engines_silence_during_a_slow_replay_and_after_its_burst() {
    let mut lab = StampLab::start(LIVE_CHANNEL).await;
    let quiet = lab.records_for(Duration::from_millis(2_500)).await;
    assert_eq!(quiet.last().map(|&(_, stated)| stated / 1_000), Some(2));

    // 10 shows the gap; its replay answers after 4.5 s, longer than the gateway's 3 s allowance.
    for live in [10..=10, 11..=11, 12..=111] {
        publish(&lab.live, live);
        let records = lab.records_for(Duration::from_millis(1_500)).await;
        let (first_after, first) = records[0];
        assert!(
            first_after <= DEFAULT_LOAD_TICK && first < 1_000,
            "{records:?}"
        );
        assert!(
            records.iter().all(|&(_, stated)| stated < 1_600),
            "{records:?}"
        );
    }
    assert_eq!(lab.relay.counts().relayed, 1, "the replay still runs");

    lab.answer_gap(1..=9);
    let answered = tokio::time::Instant::now();
    let mut stamped = Vec::new();
    for sequence in 1..=111 {
        let batch = lab.next().await;
        assert!(!load_only_marker(&batch));
        assert_eq!(batch.sequence_number, sequence);
        assert_eq!(batch.replayed, sequence <= 9);
        stamped.extend(stated_silence(&batch).map(|stated| (sequence, stated)));
    }
    assert_eq!(answered.elapsed(), Duration::ZERO, "one burst");
    assert_eq!(stamped, [(1, 1_500)], "one stamp for the burst");

    let refresh = lab.next().await;
    assert_eq!(answered.elapsed(), STAMP_MAX_GAP);
    assert!(load_only_marker(&refresh) && !refresh.replayed);
    assert_eq!(
        (refresh.sequence_number, stated_silence(&refresh)),
        (111, Some(1_520)),
        "relaying held batches is not the engine's progress"
    );
}

#[tokio::test(start_paused = true)]
async fn a_slow_subscriber_gets_each_batch_of_the_burst_after_a_replay_once() {
    // Too small a channel makes it lag and refill; the full one hands it each live batch.
    for (live_channel, lags) in [(4, true), (LIVE_CHANNEL, false)] {
        let mut lab = StampLab::start(live_channel).await;
        publish(&lab.live, 10..=60);
        yield_settled().await;
        let read_live = tokio::time::Instant::now();
        tokio::time::sleep(Duration::from_secs(1)).await;
        lab.answer_gap(1..=9);
        yield_until("burst relayed", || lab.relay.counts().relayed == 61).await;

        let mut next = 1;
        let mut record_times = Vec::new();
        let mut unstamped = 0;
        let drained = timeout(Duration::from_secs(10), async {
            while next <= 60 {
                let batch = lab.next().await;
                if let Some(stated) = stated_silence(&batch) {
                    assert_eq!(
                        u128::from(stated),
                        read_live.elapsed().as_millis(),
                        "progress is a live batch read, not one relayed after the replay"
                    );
                    record_times.push(tokio::time::Instant::now());
                }
                if !load_only_marker(&batch) {
                    assert_eq!(batch.sequence_number, next);
                    assert_eq!(batch.replayed, next <= 9, "batch {next}");
                    unstamped += u32::from(batch.load.is_none());
                    next += 1;
                }
                tokio::time::advance(Duration::from_millis(7)).await;
            }
        })
        .await;
        assert!(drained.is_ok(), "timed out waiting for batch {next}");
        assert_eq!(lab.relay.counts().subscribers_lagged >= 1, lags);
        assert!(unstamped > 30, "{unstamped}");
        assert!(record_times
            .windows(2)
            .all(|pair| pair[1] - pair[0] >= STAMP_CHANGE_FLOOR));
    }
}

#[tokio::test(start_paused = true)]
async fn publisher_incarnation_rides_every_stamped_suppressed_and_load_only_path() {
    struct ToggleLoads {
        available: AtomicBool,
        running: AtomicU64,
    }
    impl LoadSource for ToggleLoads {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            if !self.available.load(Ordering::Relaxed) {
                return None;
            }
            let running = u32::try_from(self.running.load(Ordering::Relaxed)).ok()?;
            Some(common::EngineLoad {
                running_requests: running,
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            })
        }
    }

    let loads = Arc::new(ToggleLoads {
        available: AtomicBool::new(true),
        running: AtomicU64::new(3),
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
        heartbeat_interval: Duration::from_millis(500),
        heartbeat_backoff: Duration::from_secs(2),
    });
    const INC: u64 = 0xDEAD_BEEF_CAFE_1234;
    let (tx, rx) = broadcast::channel(32);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut sub = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: INC,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: true,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_millis(500),
        heartbeat_backoff: Duration::from_secs(2),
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

    let pre0 = next_batch(&mut sub).await;
    let pre1 = next_batch(&mut sub).await;
    for (rank, batch) in [(0, &pre0), (1, &pre1)] {
        assert_eq!((batch.dp_rank, batch.sequence_number), (Some(rank), 0));
        assert!(load_only_marker(batch));
        assert!(batch.events.is_empty());
        assert!(batch.snapshot.is_none());
        assert_eq!(batch.publisher_incarnation, INC);
    }

    tokio::time::advance(Duration::from_millis(4)).await;
    send(0, 1);
    let skipped = next_batch(&mut sub).await;
    assert_eq!((skipped.dp_rank, skipped.sequence_number), (Some(0), 1));
    assert!(skipped.load.is_none());
    assert_eq!(skipped.publisher_incarnation, INC);

    tokio::time::advance(Duration::from_millis(8)).await;
    send(0, 2);
    let unchanged = next_batch(&mut sub).await;
    assert_eq!((unchanged.dp_rank, unchanged.sequence_number), (Some(0), 2));
    assert!(unchanged.load.is_none());
    assert_eq!(unchanged.publisher_incarnation, INC);

    loads.running.store(7, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(2)).await;
    send(0, 3);
    let stamped = next_batch(&mut sub).await;
    assert_eq!((stamped.dp_rank, stamped.sequence_number), (Some(0), 3));
    assert!(!load_only_marker(&stamped));
    assert_eq!(record_of(&stamped).running_requests, 7);
    assert_eq!(stamped.publisher_incarnation, INC);

    tokio::time::advance(Duration::from_millis(3)).await;
    send(0, 4);
    let suppressed = next_batch(&mut sub).await;
    assert!(suppressed.load.is_none());
    assert_eq!(suppressed.publisher_incarnation, INC);

    loads.running.store(9, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(22)).await;
    send(1, 1);
    let preempted_refresh = next_batch(&mut sub).await;
    assert_eq!(
        (preempted_refresh.dp_rank, preempted_refresh.sequence_number),
        (Some(0), 4)
    );
    assert!(load_only_marker(&preempted_refresh));
    assert!(preempted_refresh.events.is_empty());
    assert_eq!(record_of(&preempted_refresh).running_requests, 9);
    assert_eq!(preempted_refresh.publisher_incarnation, INC);

    let rank1_stamped = next_batch(&mut sub).await;
    assert_eq!(
        (rank1_stamped.dp_rank, rank1_stamped.sequence_number),
        (Some(1), 1)
    );
    assert!(!load_only_marker(&rank1_stamped));
    assert_eq!(rank1_stamped.publisher_incarnation, INC);

    tokio::time::advance(Duration::from_millis(3)).await;
    send(0, 5);
    let tail_suppressed = next_batch(&mut sub).await;
    assert!(tail_suppressed.load.is_none());
    assert_eq!(tail_suppressed.publisher_incarnation, INC);

    loads.running.store(11, Ordering::Relaxed);
    let tick_refresh = next_batch(&mut sub).await;
    assert_eq!(
        (tick_refresh.dp_rank, tick_refresh.sequence_number),
        (Some(0), 5)
    );
    assert!(load_only_marker(&tick_refresh));
    assert_eq!(record_of(&tick_refresh).running_requests, 11);
    assert_eq!(tick_refresh.publisher_incarnation, INC);

    loads.available.store(false, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(25)).await;
    send(0, 6);
    let no_sample = next_batch(&mut sub).await;
    assert_eq!((no_sample.dp_rank, no_sample.sequence_number), (Some(0), 6));
    assert!(no_sample.load.is_none());
    assert_eq!(no_sample.publisher_incarnation, INC);

    loads.available.store(true, Ordering::Relaxed);
    let rank1_change = next_batch(&mut sub).await;
    assert_eq!(
        (rank1_change.dp_rank, rank1_change.sequence_number),
        (Some(1), 1)
    );
    assert!(load_only_marker(&rank1_change));
    assert_eq!(rank1_change.publisher_incarnation, INC);

    let rank0_beat = next_batch(&mut sub).await;
    assert_eq!(
        (rank0_beat.dp_rank, rank0_beat.sequence_number),
        (Some(0), 6)
    );
    assert!(load_only_marker(&rank0_beat));
    assert_eq!(rank0_beat.publisher_incarnation, INC);

    let (tx_bare, rx_bare) = broadcast::channel(4);
    let (bare_source, bare_installed) = load_slot(None);
    let mut bare = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::new(),
        refilled: false,
        pending_live: None,
        rx: rx_bare,
        generation: 0,
        incarnation: INC,
        sent: BTreeMap::new(),
        ranks: vec![0],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source: bare_source,
        source_installed: bare_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: false,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_millis(500),
        heartbeat_backoff: Duration::from_secs(2),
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
    let _ = tx_bare.send(Live::Batch(EncodedBatch::new(&common::KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        ..Default::default()
    })));
    let no_source = next_batch(&mut bare).await;
    assert_eq!(no_source.sequence_number, 1);
    assert!(no_source.load.is_none());
    assert_eq!(no_source.publisher_incarnation, INC);
}

/// Two ranks whose running counts a test moves, each move counted as a write.
struct Counted {
    running: [AtomicU64; 2],
    /// A request of the first rank ends right behind its next read.
    ends_at_read: AtomicBool,
    asked: [AtomicU64; 2],
    moved: LoadSignal,
}

impl Counted {
    fn new(first: u64, second: u64) -> Arc<Self> {
        Arc::new(Self {
            running: [AtomicU64::new(first), AtomicU64::new(second)],
            ends_at_read: AtomicBool::new(false),
            asked: [AtomicU64::new(0), AtomicU64::new(0)],
            moved: LoadSignal::default(),
        })
    }

    fn runs(&self, rank: usize, running: u64) {
        self.running[rank].store(running, Ordering::Relaxed);
        self.moved.bump();
    }

    fn asked(&self) -> [u64; 2] {
        [0, 1].map(|rank: usize| self.asked[rank].load(Ordering::Relaxed))
    }

    fn subscriber(self: &Arc<Self>, rx: broadcast::Receiver<Live>) -> Subscriber {
        let relay = KvEventRelay::new(RelayConfig::for_publisher(
            "tcp://127.0.0.1:1",
            None,
            "kv",
            2,
        ));
        let (source, source_installed) = load_slot(Some(Arc::clone(self) as Arc<dyn LoadSource>));
        Subscriber {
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
            records_before_first_batch: true,
            load_tick: DEFAULT_LOAD_TICK,
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
            heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
            clocks: vec![RankClock::new(), RankClock::new()],
            subscribed_at: tokio::time::Instant::now(),
            next_tick: None,
            tick_sleep: None,
            due: VecDeque::new(),
            prefer_live: false,
            sample: 0,
            last_telemetry_at: BTreeMap::new(),
            yield_before_next: false,
            has_unstamped_buffered: false,
        }
    }
}

impl LoadSource for Counted {
    fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        let rank = usize::try_from(dp_rank?).ok()?;
        self.asked[rank].fetch_add(1, Ordering::Relaxed);
        let running = self.running[rank].load(Ordering::Relaxed);
        if rank == 0 && self.ends_at_read.swap(false, Ordering::Relaxed) {
            self.runs(0, running - 1);
        }
        Some(common::EngineLoad {
            running_requests: u32::try_from(running).ok()?,
            max_total_num_tokens: Some(4_096),
            ..Default::default()
        })
    }

    fn load_signal(&self) -> Option<LoadSignal> {
        Some(self.moved.clone())
    }
}

#[tokio::test(start_paused = true)]
async fn a_request_that_ends_is_reported_ahead_of_the_load_tick() {
    let engine = Counted::new(2, 5);
    let (_live, rx) = broadcast::channel(4);
    let start = tokio::time::Instant::now();
    let mut sub = engine.subscriber(rx);
    // A rank with no load, read at each tick: `next` must not wait on its read, or it spins,
    // which hangs the test on the paused clock.
    sub.ranks.push(-1);
    sub.clocks.push(RankClock::new());
    let mut heard = Vec::new();
    let mut hear = async |sub: &mut Subscriber| {
        let batch = next_batch(sub).await;
        assert!(load_only_marker(&batch));
        let running = record_of(&batch).running_requests;
        heard.push((start.elapsed().as_millis(), batch.dp_rank, running));
    };
    let wait = || tokio::time::advance(Duration::from_millis(30));

    hear(&mut sub).await;
    hear(&mut sub).await;
    wait().await;
    engine.runs(0, 3);
    hear(&mut sub).await;
    wait().await;
    engine.runs(0, 2);
    let [first, second] = engine.asked();
    hear(&mut sub).await;
    assert_eq!(
        engine.asked(),
        [first + 1, second + 1],
        "one read a rank finds the end and is the record sent"
    );
    engine.runs(0, 1);
    hear(&mut sub).await;
    engine.runs(1, 6);
    hear(&mut sub).await;
    assert_eq!(
        heard,
        [
            (100, Some(0), 2),
            (100, Some(1), 5),
            (200, Some(0), 3),
            (230, Some(0), 2),
            (250, Some(0), 1),
            (300, Some(1), 6),
        ],
        "a start waits for the tick; an end goes out at once, one read each 20 ms"
    );

    tokio::time::advance(DEFAULT_LOAD_TICK).await;
    engine.runs(0, 0);
    let [first, second] = engine.asked();
    let batch = next_batch(&mut sub).await;
    let record = record_of(&batch);
    assert_eq!(start.elapsed(), DEFAULT_LOAD_TICK * 4, "at a tick");
    assert_eq!((batch.dp_rank, record.running_requests), (Some(0), 0));
    assert_eq!(record.max_total_num_tokens, Some(4_096), "the tick's own");
    assert_eq!(engine.asked(), [first + 1, second + 1], "one read a rank");
}

#[tokio::test(start_paused = true)]
async fn a_request_that_ends_is_reported_between_another_ranks_buffered_batches() {
    const STEP: Duration = Duration::from_millis(7);
    const BATCHES: u64 = 8;
    let batch = |rank: i32, sequence_number: u64| common::KvEventBatch {
        sequence_number,
        dp_rank: Some(rank),
        ..Default::default()
    };
    let batches = || std::iter::once(batch(0, 1)).chain((1..=BATCHES).map(|seq| batch(1, seq)));
    let snapshot = || {
        let mut state = LiveState::new();
        for (rank, chunks) in [(0, 1), (1, BATCHES as i64)] {
            let blocks = (1..=CHUNK_BLOCKS as i64 * chunks).map(|block_hash| common::KvBlock {
                block_hash,
                block_size: 16,
                ..Default::default()
            });
            state.apply(&common::KvEventBatch {
                events: vec![common::KvCacheEvent {
                    event_id: 1,
                    data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                        blocks: blocks.collect(),
                        ..Default::default()
                    })),
                }],
                ..batch(rank, 1)
            });
        }
        let cut = RankCut {
            through: BATCHES,
            unknown_before: 0,
        };
        let cuts = BTreeMap::from([(Some(0), cut), (Some(1), cut)]);
        let chunks = Arc::new(SnapshotChunks::new(state.snapshot(), &cuts, 1.0));
        assert_eq!(chunks.chunk_count(), 1 + BATCHES as u32);
        let built = watch::channel(Some(Ok(chunks))).1;
        SnapshotPhase::Building(Arc::new(SnapshotBuild {
            cuts,
            generation: 0,
            timestamp: 1.0,
            built,
        }))
    };

    let mut late = Vec::new();
    for from in ["snapshot", "replay", "live"] {
        let engine = Counted::new(2, 5);
        let (live, rx) = broadcast::channel(16);
        let mut sub = engine.subscriber(rx);
        match from {
            "snapshot" => sub.snapshot = snapshot(),
            "replay" => sub.replay = batches().map(|batch| EncodedBatch::new(&batch)).collect(),
            _ => batches().for_each(|batch| {
                let _ = live.send(Live::Batch(EncodedBatch::new(&batch)));
            }),
        }
        let first = next_batch(&mut sub).await;
        assert_eq!(first.dp_rank, Some(0), "{from}");
        assert_eq!(record_of(&first).running_requests, 2, "{from}");

        let mut passed = 0;
        for running in [1, 0] {
            engine.runs(0, running);
            let ended = tokio::time::Instant::now();
            let record = loop {
                tokio::time::advance(STEP).await;
                let batch = next_batch(&mut sub).await;
                if batch.dp_rank == Some(0) {
                    break batch;
                }
                passed += u64::from(!load_only_marker(&batch));
            };
            assert!(load_only_marker(&record), "{from}");
            let stated = u64::from(record_of(&record).running_requests);
            assert_eq!(stated, running, "{from}");
            assert!(ended.elapsed() >= STAMP_MAX_GAP, "{from}: read too soon");
            if ended.elapsed() > STAMP_MAX_GAP + STEP || passed >= BATCHES {
                late.push((from, running, ended.elapsed().as_millis(), passed));
            }
        }
    }
    assert!(
        late.is_empty(),
        "(source, running, ms, batches ahead): {late:?}"
    );
}

fn event(rank: i32, sequence_number: u64) -> common::KvEventBatch {
    common::KvEventBatch {
        sequence_number,
        dp_rank: Some(rank),
        ..Default::default()
    }
}

/// Hands `sub` the batches as a replay and reads them.
async fn replayed(sub: &mut Subscriber, batches: &[(i32, u64)]) -> Vec<Option<u32>> {
    let mut running = Vec::new();
    for &(rank, sequence) in batches {
        sub.replay
            .push_back(EncodedBatch::new(&event(rank, sequence)));
        let batch = next_batch(sub).await;
        assert!(!load_only_marker(&batch));
        running.push(batch.load.map(|load| load.running_requests));
    }
    running
}

#[tokio::test(start_paused = true)]
async fn a_request_that_ends_behind_its_ranks_sample_is_reported_within_the_gap() {
    let mut behind = Vec::new();
    for (case, primed, runs) in [
        ("first stamp", 1, 2),
        ("later stamp", 0, 2),
        ("behind a start that no record told", 0, 3),
    ] {
        let engine = Counted::new(2, 5);
        let (_live, rx) = broadcast::channel(4);
        let mut sub = engine.subscriber(rx);
        replayed(&mut sub, &[(primed, 1)]).await;
        tokio::time::advance(Duration::from_millis(25)).await;
        if runs > 2 {
            engine.runs(0, runs);
            let [asked, _] = engine.asked();
            replayed(&mut sub, &[(1, 1)]).await;
            assert_eq!(engine.asked()[0], asked + 1, "the start is read");
            tokio::time::advance(Duration::from_millis(25)).await;
        }
        let ended = tokio::time::Instant::now();
        engine.ends_at_read.store(true, Ordering::Relaxed);
        let stamped = u32::try_from(runs).ok();
        assert_eq!(replayed(&mut sub, &[(0, 2)]).await, [stamped], "{case}");

        let record = next_batch(&mut sub).await;
        assert!(load_only_marker(&record), "{case}");
        assert_eq!(record.dp_rank, Some(0), "{case}");
        let stated = u64::from(record_of(&record).running_requests);
        assert_eq!(stated, runs - 1, "{case}");
        behind.push((case, ended.elapsed().as_millis()));
    }
    assert!(behind.iter().all(|(_, ms)| *ms == 20), "{behind:?}");
}

#[tokio::test(start_paused = true)]
async fn counts_that_fall_at_each_poll_hold_back_no_batch_and_no_failure() {
    for (falling, as_replay) in [(0, false), (1, false), (1, true)] {
        let engine = Counted::new(100, 100);
        let (live, rx) = broadcast::channel(4);
        let mut sub = engine.subscriber(rx);
        replayed(&mut sub, &[(0, 1), (1, 1)]).await;
        if as_replay {
            sub.replay.push_back(EncodedBatch::new(&event(0, 2)));
        } else {
            let _ = live.send(Live::Batch(EncodedBatch::new(&event(0, 2))));
        }
        let _ = live.send(Live::Failed("gone".to_string()));

        let mut load_only = Vec::new();
        for running in (80..100).rev() {
            tokio::time::advance(Duration::from_millis(25)).await;
            engine.runs(falling, running);
            match sub.next().await.expect("the stream is open") {
                Ok(wire) => load_only.push(load_only_marker(&wire_to_batch(wire))),
                Err(_) => break,
            }
        }
        assert_eq!(
            load_only,
            [true, false, true],
            "rank {falling} falls, replay={as_replay}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_write_during_a_trailing_refresh_is_read_behind_the_tick() {
    for (case, primed, second_runs) in [
        ("a write ahead of the tick too", &[(0, 1), (1, 1)][..], 6),
        (
            "no other write, and no record of the second rank",
            &[(0, 1)],
            5,
        ),
    ] {
        let engine = Counted::new(2, 5);
        let (_live, rx) = broadcast::channel(4);
        let start = tokio::time::Instant::now();
        let mut sub = engine.subscriber(rx);
        tokio::time::advance(Duration::from_millis(70)).await;
        replayed(&mut sub, primed).await;
        tokio::time::advance(Duration::from_millis(10)).await;
        assert_eq!(replayed(&mut sub, &[(0, 2)]).await, [None]);
        assert_eq!(
            sub.clocks[0].trailing_refresh_at(),
            Some(start + DEFAULT_LOAD_TICK),
            "the refresh and the tick fall together"
        );
        tokio::time::advance(STAMP_MAX_GAP).await;

        if second_runs != 5 {
            engine.runs(1, second_runs);
        }
        engine.ends_at_read.store(true, Ordering::Relaxed);
        let [first, second] = engine.asked();
        let mut heard = Vec::new();
        for _ in 0..3 {
            let batch = next_batch(&mut sub).await;
            let running = u64::from(record_of(&batch).running_requests);
            heard.push((start.elapsed().as_millis(), batch.dp_rank, running));
            if heard.len() == 1 {
                let once = [first + 1, second + 1];
                assert_eq!(engine.asked(), once, "{case}: one read a rank");
            }
        }
        let told = [
            (100, Some(0), 2),
            (100, Some(1), second_runs),
            (120, Some(0), 1),
        ];
        assert_eq!(heard, told, "{case}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_unread_write_leaves_a_batchs_own_refresh_with_the_batch() {
    let engine = Counted::new(2, 5);
    let (_live, rx) = broadcast::channel(4);
    let mut sub = engine.subscriber(rx);
    replayed(&mut sub, &[(0, 1), (1, 1)]).await;
    tokio::time::advance(Duration::from_millis(5)).await;
    assert_eq!(replayed(&mut sub, &[(0, 2)]).await, [None]);
    let due_at = sub.clocks[0].trailing_refresh_at();
    assert!(due_at.is_some());

    tokio::time::advance(STAMP_MAX_GAP).await;
    let asked = engine.asked();
    assert!(!sub.queue_overdue_refreshes(Some(0)).await);
    assert_eq!(engine.asked(), asked, "no write, no read");
    engine.runs(1, 6);
    assert!(!sub.queue_overdue_refreshes(Some(0)).await);
    assert!(sub.due.is_empty());
    assert_eq!(sub.clocks[0].trailing_refresh_at(), due_at);
    assert_eq!(replayed(&mut sub, &[(0, 3)]).await, [Some(2)]);
}

#[tokio::test(start_paused = true)]
async fn a_request_that_ends_restarts_its_ranks_heartbeats() {
    let engine = Counted::new(2, 5);
    let (_live, rx) = broadcast::channel(4);
    let start = tokio::time::Instant::now();
    let mut sub = engine.subscriber(rx);
    let mut hear = async || loop {
        let batch = next_batch(&mut sub).await;
        if batch.dp_rank == Some(0) {
            let capacity = record_of(&batch).max_total_num_tokens;
            break (start.elapsed().as_millis(), capacity);
        }
    };
    assert_eq!(hear().await, (100, Some(4_096)));
    assert_eq!(hear().await, (1_100, Some(4_096)));
    assert_eq!(hear().await, (2_100, Some(4_096)));
    tokio::time::advance(Duration::from_millis(30)).await;
    engine.runs(0, 1);
    assert_eq!(hear().await, (2_130, None), "an end's record is the core");
    assert_eq!(
        hear().await,
        (3_200, Some(4_096)),
        "the full record follows within a heartbeat, not a backoff"
    );
}

#[tokio::test]
async fn load_sourced_resume_restart_and_multichunk_snapshot_preserve_incarnation() {
    async fn read_refresh(stream: &mut BoxStream<common::KvEventBatch>) -> common::KvEventBatch {
        timeout(Duration::from_millis(50), stream.next())
            .await
            .expect("trailing refresh arrived before first load tick")
            .expect("stream open")
            .expect("refresh batch")
    }

    let lab = rank_lab(
        1,
        16,
        [
            Duration::from_millis(100),
            Duration::from_secs(5),
            Duration::from_secs(10),
        ],
    )
    .await;
    let snap_lab = rank_lab(
        1,
        2,
        [
            Duration::from_millis(100),
            Duration::from_secs(5),
            Duration::from_secs(10),
        ],
    )
    .await;
    tokio::time::pause();

    let loads = StubLoads::new(3, 1);
    lab.relay
        .set_load_source(Arc::clone(&loads) as Arc<dyn LoadSource>);
    lab.relay.start();
    let inc1 = lab.relay.incarnation();
    assert_ne!(inc1, 0);
    lab.relay.preload((0..=5).map(|seq| common::KvEventBatch {
        sequence_number: seq,
        dp_rank: Some(0),
        ..Default::default()
    }));

    let mut initial = lab.subscribe(0).expect("initial history");
    for expected in 0..=5 {
        let batch = read(&mut initial).await;
        assert_eq!(batch.sequence_number, expected);
        assert_eq!(batch.publisher_incarnation, inc1);
        assert_eq!(batch.load.is_some(), expected == 0);
    }
    let initial_refresh = read_refresh(&mut initial).await;
    assert!(load_only_marker(&initial_refresh));
    assert_eq!(initial_refresh.sequence_number, 5);
    assert_eq!(initial_refresh.publisher_incarnation, inc1);

    let mut resumed = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 2,
            publisher_incarnation: inc1,
            ..Default::default()
        })
        .expect("matching incarnation resumes");
    for expected in 3..=5 {
        let batch = read(&mut resumed).await;
        assert_eq!(batch.sequence_number, expected);
        assert_eq!(batch.publisher_incarnation, inc1);
        assert_eq!(batch.load.is_some(), expected == 3);
    }
    let resumed_refresh = read_refresh(&mut resumed).await;
    assert!(load_only_marker(&resumed_refresh));
    assert_eq!(resumed_refresh.sequence_number, 5);
    assert_eq!(resumed_refresh.publisher_incarnation, inc1);

    let generation = lab.relay.shared.restart_rank(0, Some(0));
    let _ = lab.relay.live.send(Live::Restart { generation });
    let inc_after = lab.relay.incarnation();
    assert_ne!(inc_after, inc1);
    let restart_err = read_error(&mut initial).await;
    assert_eq!(restart_err.code(), tonic::Code::DataLoss);

    lab.relay.preload((0..=2).map(|seq| common::KvEventBatch {
        sequence_number: seq,
        dp_rank: Some(0),
        ..Default::default()
    }));
    let stale = refused(lab.relay.subscribe(common::SubscribeKvEventsRequest {
        start_sequence_number: 1,
        publisher_incarnation: inc1,
        ..Default::default()
    }));
    assert_eq!(stale.code(), tonic::Code::OutOfRange);
    assert!(stale.message().contains("publisher incarnation"));
    let mut fresh = lab.subscribe(0).expect("fresh after restart");
    for expected in 0..=2 {
        let batch = read(&mut fresh).await;
        assert_eq!(batch.sequence_number, expected);
        assert_eq!(batch.publisher_incarnation, inc_after);
        if expected == 0 {
            assert_eq!(record_of(&batch).max_total_num_tokens, Some(4_096));
        } else {
            assert!(batch.load.is_none());
        }
    }

    snap_lab.relay.set_load_source(StubLoads::new(6, 2));
    snap_lab.relay.start();
    let inc2 = snap_lab.relay.incarnation();
    assert_ne!(inc2, 0);
    assert_ne!(inc2, inc1);
    assert_ne!(inc2, inc_after);
    let total_blocks = i64::try_from(CHUNK_BLOCKS + 128).expect("block count fits i64");
    let mid = total_blocks / 2;
    let stored_batch = |seq: u64, range: RangeInclusive<i64>| common::KvEventBatch {
        sequence_number: seq,
        dp_rank: Some(0),
        events: vec![common::KvCacheEvent {
            event_id: seq,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                blocks: range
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
    };
    snap_lab.relay.preload([
        stored_batch(0, 1..=1),
        stored_batch(1, 2..=mid),
        stored_batch(2, (mid + 1)..=total_blocks),
        common::KvEventBatch {
            sequence_number: 3,
            dp_rank: Some(0),
            ..Default::default()
        },
    ]);

    let mut snap = snap_lab.subscribe(0).expect("multi-chunk snapshot");
    const MAX_SNAPSHOT_CHUNKS: u32 = 16;
    let mut expected_count = None;
    let mut chunks = Vec::new();
    loop {
        let batch = read(&mut snap).await;
        assert_eq!(batch.publisher_incarnation, inc2);
        assert!(!load_only_marker(&batch));
        let marker = batch.snapshot.expect("snapshot chunk");
        let count = *expected_count.get_or_insert(marker.count);
        assert!((2..=MAX_SNAPSHOT_CHUNKS).contains(&count));
        assert_eq!(marker.count, count);
        let index = u32::try_from(chunks.len()).expect("chunk index fits u32");
        assert_eq!(marker.index, index);
        let last = index + 1 == count;
        chunks.push(batch);
        if last {
            break;
        }
    }
    assert!(chunks.len() >= 2);
    assert!(chunks[0].load.is_some());
    assert!(chunks[1..].iter().all(|chunk| chunk.load.is_none()));
    let chunk_count = u64::try_from(chunks.len()).expect("chunk count fits u64");
    for (idx, chunk) in chunks.iter().enumerate() {
        let expected_seq = 3u64
            .saturating_sub(chunk_count - 1)
            .saturating_add(u64::try_from(idx).expect("idx fits u64"));
        assert_eq!(chunk.sequence_number, expected_seq);
        assert_eq!(chunk.publisher_incarnation, inc2);
    }
    let snap_refresh = read_refresh(&mut snap).await;
    assert!(load_only_marker(&snap_refresh));
    assert_eq!(snap_refresh.sequence_number, 3);
    assert_eq!(snap_refresh.publisher_incarnation, inc2);
}

#[tokio::test]
async fn a_late_load_source_installed_on_an_ahead_clock_does_not_delay_a_behind_subscriber() {
    let tick = Duration::from_millis(50);
    let endpoint = "inproc://late-load-source-clamp";
    let transport = MpscZmqTransport::default();
    let _live = transport.add_live_channel(endpoint);
    let mut cfg = RelayConfig::for_publisher(endpoint, None, "kv", 1);
    cfg.load_tick = tick;
    let relay = KvEventRelay::with_transport(cfg, None, Arc::new(transport));

    let (parked_tx, parked_rx) = std_mpsc::channel();
    let (done_tx, done_rx) = std_mpsc::channel();
    let (cancel_tx, cancel_rx) = oneshot::channel::<()>();
    let sub_relay = Arc::clone(&relay);
    let thread = std::thread::spawn(move || {
        let rt = Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("behind runtime");
        rt.block_on(async move {
            let req = common::SubscribeKvEventsRequest {
                load_records_before_first_batch: true,
                ..Default::default()
            };
            let mut stream = sub_relay.subscribe(req).expect("subscribe");
            let mut next = pin!(stream.next());
            let initial = poll_fn(|cx| Poll::Ready(next.as_mut().poll(cx))).await;
            assert!(
                initial.is_pending(),
                "no heartbeat before a load source exists"
            );
            tokio::time::advance(tick * 2).await;
            let after_idle = poll_fn(|cx| Poll::Ready(next.as_mut().poll(cx))).await;
            assert!(
                after_idle.is_pending(),
                "no heartbeat while load source remains absent"
            );
            let observed_from = TokioInstant::now();
            let _ = parked_tx.send(());
            let batch = tokio::select! {
                batch = next => batch,
                _ = cancel_rx => return,
            };
            let load = batch
                .expect("an open stream")
                .expect("a heartbeat")
                .load
                .expect("a load record");
            let _ = done_tx.send((load, observed_from.elapsed()));
        });
    });

    struct ThreadCleanup {
        cancel: Option<oneshot::Sender<()>>,
        thread: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for ThreadCleanup {
        fn drop(&mut self) {
            drop(self.cancel.take());
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }
    let mut cleanup = ThreadCleanup {
        cancel: Some(cancel_tx),
        thread: Some(thread),
    };

    parked_rx
        .recv_timeout(MOCK_DEADLINE)
        .expect("subscriber parked");
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(10)).await;
    assert!(relay.set_load_source(StubLoads::new(99, 0)));
    let (load, waited) = done_rx
        .recv_timeout(MOCK_DEADLINE)
        .expect("first heartbeat");
    tokio::time::resume();

    drop(cleanup.cancel.take());
    cleanup
        .thread
        .take()
        .expect("thread handle")
        .join()
        .expect("behind runtime exited cleanly");

    assert!(load.load_only && load.sample == 1, "{load:?}");
    assert_eq!(load.running_requests, 99, "{load:?}");
    assert!(
        waited >= tick && waited < tick * 2,
        "expected first heartbeat after one load_tick ({tick:?}), got {waited:?}"
    );
}
