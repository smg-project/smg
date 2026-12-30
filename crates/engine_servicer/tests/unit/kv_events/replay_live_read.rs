use futures::FutureExt;
use tokio::task::coop::has_budget_remaining;

use super::*;

const LIVE: &str = "inproc://read-live";
const REPLAY: &str = "inproc://read-replay";
const STEP: Duration = Duration::from_millis(200);

struct CountedSub {
    inner: Box<dyn SubFrameStream>,
    read: Arc<AtomicU64>,
}

impl SubFrameStream for CountedSub {
    fn recv(&mut self) -> BoxFuture<'_, FrameResult> {
        Box::pin(async move {
            let received = self.inner.recv().await;
            self.read.fetch_add(1, Ordering::Relaxed);
            received
        })
    }
}

/// A replay that gives one batch every [`STEP`] from the sequence asked, without an end marker.
struct TricklingReplay {
    next: u64,
}

impl ReplayFrameStream for TricklingReplay {
    fn recv(&mut self) -> BoxFuture<'_, FrameResult> {
        Box::pin(async move {
            tokio::time::sleep(STEP).await;
            self.next += 1;
            Ok(vllm_replay_frame(self.next - 1, &empty_batch()))
        })
    }
}

/// [`MpscZmqTransport`] with its live reads counted, whose replay trickles once its plans are used.
#[derive(Default)]
struct ReadTransport {
    inner: MpscZmqTransport,
    planned: usize,
    read: Arc<AtomicU64>,
}

impl ZmqFrameTransport for ReadTransport {
    fn subscribe(
        &self,
        endpoint: &str,
        topic: &str,
    ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>> {
        let subscribed = self.inner.subscribe(endpoint, topic);
        Box::pin(async move {
            Ok(Box::new(CountedSub {
                inner: subscribed.await?,
                read: Arc::clone(&self.read),
            }) as Box<dyn SubFrameStream>)
        })
    }

    fn open_replay(
        &self,
        endpoint: &str,
        from: u64,
    ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        let planned = self.inner.replay_calls().len() < self.planned;
        let opened = self.inner.open_replay(endpoint, from);
        if planned {
            return opened;
        }
        Box::pin(async move {
            Ok(Box::new(TricklingReplay { next: from }) as Box<dyn ReplayFrameStream>)
        })
    }
}

struct ReadLab {
    transport: Arc<ReadTransport>,
    live: FrameTx,
    loads: Arc<StubLoads>,
    relay: Arc<KvEventRelay>,
}

fn empty_batch() -> Vec<u8> {
    wire_batch_payload(1.0, serde_json::json!([]))
}

fn start_read_lab(plans: Vec<ReplayPlan>) -> ReadLab {
    let transport = Arc::new(ReadTransport {
        planned: plans.len(),
        ..ReadTransport::default()
    });
    let live = transport.inner.add_live_channel(LIVE);
    for plan in plans {
        transport.inner.push_replay(REPLAY, plan);
    }
    let relay = KvEventRelay::with_transport(
        RelayConfig::from_sources(
            vec![RankSource {
                rank: 0,
                endpoint: LIVE.into(),
                replay_endpoint: Some(REPLAY.into()),
                topic: None,
            }],
            "kv",
        ),
        None,
        Arc::clone(&transport) as Arc<dyn ZmqFrameTransport>,
    );
    let loads = StubLoads::new(1, 0);
    assert!(relay
        .load_source
        .set(Arc::clone(&loads) as Arc<dyn LoadSource>));
    relay.start();
    ReadLab {
        transport,
        live,
        loads,
        relay,
    }
}

/// A relay whose start replay found nothing and whose cursor stands on a live batch 0.
async fn start_read_lab_at_zero() -> ReadLab {
    let lab = start_read_lab(vec![ReplayPlan::Frames(vec![Ok(vllm_end_marker())])]);
    yield_until("start replay asked", || lab.replays() == 1).await;
    yield_settled().await;
    lab.publish(0);
    yield_until("batch 0 relayed", || lab.relay.counts().relayed == 1).await;
    lab
}

impl ReadLab {
    fn publish(&self, sequence: u64) {
        self.publish_payload(sequence, &empty_batch());
    }

    fn publish_payload(&self, sequence: u64, payload: &[u8]) {
        self.live
            .send(Ok(live_frame(b"kv", sequence, payload)))
            .expect("the relay reads");
    }

    fn read(&self) -> u64 {
        self.transport.read.load(Ordering::Relaxed)
    }

    fn replays(&self) -> usize {
        self.transport.inner.replay_calls().len()
    }
}

#[tokio::test(start_paused = true)]
async fn live_batches_are_read_as_progress_while_a_gaps_replay_pages() {
    let lab = start_read_lab_at_zero().await;
    let mut stream = lab
        .relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("subscribe");
    assert_eq!(read(&mut stream).await.sequence_number, 0);
    let asked = tokio::time::Instant::now();
    lab.publish(201);
    yield_until("gap replay asked", || lab.replays() == 2).await;
    assert_eq!(
        lab.loads.progress(),
        2,
        "the batch that shows the gap is progress before its replay ends"
    );
    for sequence in 202..=210 {
        tokio::time::sleep(Duration::from_secs(1)).await;
        lab.publish(sequence);
        yield_settled().await;
        assert_eq!(
            (lab.read(), lab.loads.progress()),
            (sequence - 199, sequence - 199),
            "batch {sequence} is read while the replay pages"
        );
    }
    assert_eq!(lab.relay.counts().relayed, 1, "the replay still runs");

    let budget = DEFAULT_REPLAY_TIMEOUT * REPLAY_BUDGET_TIMEOUTS;
    let sequences = tokio::time::timeout_at(asked + budget + STEP, async {
        let mut sequences = Vec::new();
        while sequences.last() != Some(&210) {
            let batch = read_paused(&mut stream).await;
            if !load_only_marker(&batch) {
                sequences.push(batch.sequence_number);
            }
        }
        sequences
    })
    .await
    .expect("batch 210 follows the replay");
    assert_eq!(asked.elapsed(), budget);
    let recovered = lab.relay.counts().gap_batches_recovered;
    let expected: Vec<u64> = (1..=recovered).chain(201..=210).collect();
    assert_eq!(
        sequences, expected,
        "live batches follow the replay, in order"
    );
    assert_eq!(lab.loads.progress(), 11, "each live batch is progress once");
    assert_eq!(lab.relay.counts().publisher_gaps, 1);
}

/// [`read`] without a bound: its deadline would fire first under a paused clock.
async fn read_paused(stream: &mut BoxStream<common::KvEventBatch>) -> common::KvEventBatch {
    stream.next().await.expect("open stream").expect("a batch")
}

#[tokio::test(start_paused = true)]
async fn live_batches_are_read_as_progress_while_the_start_replay_pages() {
    let lab = start_read_lab(Vec::new());
    yield_until("start replay asked", || lab.replays() == 1).await;
    for sequence in 0..=4 {
        tokio::time::sleep(STEP * 2).await;
        lab.publish(sequence);
        lab.publish(sequence);
        yield_settled().await;
        assert_eq!(lab.read(), 2 * (sequence + 1));
        assert_eq!(
            lab.loads.progress(),
            sequence + 1,
            "a repeated sequence is not progress"
        );
    }
    lab.live
        .send(Ok(vec![bytes::Bytes::from_static(b"kv")]))
        .expect("the relay reads");
    yield_settled().await;
    assert_eq!(
        (lab.read(), lab.loads.progress()),
        (11, 5),
        "a message without a sequence is not progress"
    );
    let budget = DEFAULT_REPLAY_TIMEOUT * REPLAY_BUDGET_TIMEOUTS;
    tokio::time::sleep(budget).await;
    let counts = lab.relay.counts();
    assert_eq!(counts.primed_batches, 100, "one a step: {counts:?}");
    assert_eq!(
        (counts.live_duplicates, counts.publisher_restarts),
        (10, 0),
        "the held copies of replayed batches are duplicates: {counts:?}"
    );
    assert_eq!(lab.loads.progress(), 5, "each copy is progress once");
}

#[tokio::test(start_paused = true)]
async fn the_time_budget_bounds_a_page_that_never_goes_quiet() {
    let page_timeout = Duration::from_millis(525);
    let budget = page_timeout * REPLAY_BUDGET_TIMEOUTS;
    let mut replay = Replay::new(REPLAY, 0, None, page_timeout, STEP * 2);
    let paged = async {
        let mut pages = Vec::new();
        while let Some(page) = replay.next_page().await.expect("no error") {
            pages.push(sequences(&page));
        }
        pages
    };
    let transport: Arc<dyn ZmqFrameTransport> = Arc::new(ReadTransport::default());
    let asked = tokio::time::Instant::now();
    let pages = timeout(budget * 2, TASK_TRANSPORT.scope(transport, paged))
        .await
        .expect("the budget ends the replay");
    assert_eq!(asked.elapsed(), budget);
    assert_eq!(
        pages,
        [(0..10).collect::<Vec<u64>>()],
        "one page, a batch each step until the budget"
    );
    assert!(!replay.complete());
}

#[tokio::test(start_paused = true)]
async fn live_batches_are_read_while_a_restarted_publishers_start_is_replayed() {
    let lab = start_read_lab_at_zero().await;
    for sequence in 1..=9 {
        lab.publish(sequence);
    }
    yield_until("ten relayed", || lab.relay.counts().relayed == 10).await;
    lab.publish(5);
    yield_until("restart replay asked", || lab.replays() == 2).await;
    lab.publish(6);
    yield_settled().await;
    assert_eq!((lab.read(), lab.loads.progress()), (12, 12));
    tokio::time::sleep(STEP * 5).await;
    yield_until("both lives relayed", || lab.relay.counts().relayed == 17).await;
    let counts = lab.relay.counts();
    assert_eq!(
        (counts.publisher_restarts, counts.publisher_gaps),
        (1, 0),
        "{counts:?}"
    );
    assert_eq!(lab.loads.progress(), 12);
}

#[tokio::test(start_paused = true)]
async fn live_batches_past_the_held_count_stay_on_the_socket() {
    let lab = start_read_lab_at_zero().await;
    let held = LIVE_CHANNEL as u64;
    for round in 1..=2 {
        let read = lab.read();
        let first = lab.relay.counts().relayed + 1;
        lab.publish(first);
        yield_until("gap replay asked", || lab.replays() == 1 + round).await;
        for sequence in first + 1..=first + held + 10 {
            lab.publish(sequence);
        }
        yield_until("held to the bound", || lab.read() == read + 1 + held).await;
        yield_settled().await;
        assert_eq!(lab.read(), read + 1 + held, "round {round}");
        tokio::time::sleep(STEP).await;
        yield_until("all relayed", || {
            lab.relay.counts().relayed == first + held + 11
        })
        .await;
    }
    let counts = lab.relay.counts();
    assert_eq!(
        (
            counts.publisher_gaps,
            counts.gap_batches_recovered,
            counts.gap_batches_lost,
            counts.live_duplicates,
        ),
        (2, 2, 0, 0),
        "{counts:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn live_batches_past_the_held_bytes_stay_on_the_socket() {
    let lab = start_read_lab_at_zero().await;
    // With its topic and sequence frames, two of them are the bound exactly.
    let half = vec![0xc1; HELD_LIVE_BYTES / 2 - 2 - 8];
    for round in 1..=2 {
        let read = lab.read();
        let first = lab.relay.counts().relayed + 1;
        lab.publish(first);
        yield_until("gap replay asked", || lab.replays() == 1 + round).await;
        for sequence in first + 1..=first + 3 {
            lab.publish_payload(sequence, &half);
        }
        yield_settled().await;
        assert_eq!(lab.read(), read + 3, "round {round}");
        tokio::time::sleep(STEP).await;
        yield_until("all relayed", || lab.relay.counts().relayed == first + 4).await;
    }
    assert_eq!(lab.relay.counts().undecodable_batches, 6);
}

#[tokio::test(start_paused = true)]
async fn a_receive_error_during_a_replay_is_retried_after_it() {
    let lab = start_read_lab_at_zero().await;
    lab.publish(2);
    yield_until("gap replay asked", || lab.replays() == 2).await;
    lab.publish(3);
    lab.live
        .send(Err("receive failed".to_string()))
        .expect("the relay reads");
    lab.publish(4);
    yield_settled().await;
    assert_eq!(lab.read(), 4, "nothing is read past the error");
    tokio::time::sleep(STEP).await;
    yield_until("up to the error", || lab.relay.counts().relayed == 4).await;
    yield_settled().await;
    assert_eq!(lab.read(), 4);
    tokio::time::sleep(Duration::from_millis(100)).await;
    yield_until("past the error", || lab.relay.counts().relayed == 5).await;
    assert_eq!(lab.loads.progress(), 4);
    assert_eq!(lab.relay.counts().gap_batches_lost, 0);
}

/// A [`LiveReader`] without a relay, and the live socket it reads.
async fn lone_reader(progress: &LoadSourceSlot) -> (FrameTx, LiveReader<'_>) {
    let transport = MpscZmqTransport::default();
    let live = transport.add_live_channel(LIVE);
    let reader = LiveReader {
        socket: LiveSub::Custom(transport.subscribe(LIVE, "kv").await.expect("subscribe")),
        held: VecDeque::new(),
        held_bytes: 0,
        progress,
    };
    (live, reader)
}

#[tokio::test(start_paused = true)]
async fn a_drain_of_held_messages_yields_and_loses_none() {
    let progress = LoadSourceSlot::new();
    let (live, mut reader) = lone_reader(&progress).await;
    for sequence in 0..=1 {
        live.send(Ok(live_frame(b"kv", sequence, &empty_batch())))
            .expect("the reader reads");
    }
    reader.read_during(None, yield_settled()).await;
    assert_eq!(reader.held.len(), 2);

    while has_budget_remaining() {
        consume_budget().await;
    }
    assert!(
        reader.next().now_or_never().is_none(),
        "a held message waits for the task's next turn"
    );
    for sequence in 0..=1 {
        let (received, told) = reader.next().await;
        let received = received.expect("a held message").sequence();
        assert_eq!((received, told), (Some(sequence), true));
    }
}

#[tokio::test(start_paused = true)]
async fn a_sequence_is_told_when_read_only_above_all_held_and_the_one_that_asked() {
    let progress = LoadSourceSlot::new();
    let loads = StubLoads::new(1, 0);
    assert!(progress.set(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let (live, mut reader) = lone_reader(&progress).await;
    for (after, sequence, told) in [
        (None, 1, 1),
        (None, 0, 1),
        (None, 1, 1),
        (Some(3), 2, 1),
        (Some(3), 4, 2),
    ] {
        live.send(Ok(live_frame(b"kv", sequence, &empty_batch())))
            .expect("the reader reads");
        reader.read_during(after, yield_settled()).await;
        assert_eq!(loads.progress(), told, "{sequence} read after {after:?}");
    }
    assert_eq!(reader.held.len(), 5);
}

#[tokio::test(start_paused = true)]
async fn a_repeat_behind_a_higher_sequence_is_not_progress() {
    let lab = start_read_lab(Vec::new());
    yield_until("start replay asked", || lab.replays() == 1).await;
    for sequence in [0, 1, 0] {
        lab.publish(sequence);
    }
    yield_settled().await;
    assert_eq!((lab.read(), lab.loads.progress()), (3, 2));
    tokio::time::sleep(DEFAULT_REPLAY_TIMEOUT * REPLAY_BUDGET_TIMEOUTS).await;
    yield_until("copies handled", || lab.relay.counts().live_duplicates == 3).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 0);
    assert_eq!(lab.loads.progress(), 2);
}

#[tokio::test(start_paused = true)]
async fn a_held_restart_on_a_lower_sequence_is_progress() {
    let lab = start_read_lab_at_zero().await;
    lab.publish(2);
    yield_until("gap replay asked", || lab.replays() == 2).await;
    for sequence in [3, 4, 0, 1] {
        lab.publish(sequence);
    }
    yield_settled().await;
    assert_eq!((lab.read(), lab.loads.progress()), (6, 4));
    tokio::time::sleep(STEP).await;
    yield_until("both lives relayed", || lab.relay.counts().relayed == 7).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);
    assert_eq!(lab.loads.progress(), 6, "told when the restart is handled");
}

#[tokio::test(start_paused = true)]
async fn a_held_restart_on_the_last_held_sequence_is_progress() {
    let lab = start_read_lab_at_zero().await;
    lab.publish(2);
    yield_until("gap replay asked", || lab.replays() == 2).await;
    lab.publish(3);
    let clear = serde_json::json!([{"type": "AllBlocksCleared"}]);
    lab.publish_payload(3, &wire_batch_payload(2.0, clear));
    yield_settled().await;
    assert_eq!((lab.read(), lab.loads.progress()), (4, 3));
    tokio::time::sleep(STEP).await;
    yield_until("both lives relayed", || lab.relay.counts().relayed == 5).await;
    assert_eq!(lab.relay.counts().publisher_restarts, 1);
    assert_eq!(lab.loads.progress(), 4, "told when the restart is handled");
}

#[tokio::test(start_paused = true)]
async fn a_repeated_sequence_after_a_malformed_message_is_not_progress() {
    let lab = start_read_lab_at_zero().await;
    let publish_malformed = || {
        lab.live
            .send(Ok(vec![bytes::Bytes::from_static(b"kv")]))
            .expect("the relay reads");
    };
    lab.publish(2);
    yield_until("gap replay asked", || lab.replays() == 2).await;
    lab.publish(3);
    publish_malformed();
    lab.publish(3);
    yield_settled().await;
    assert_eq!((lab.read(), lab.loads.progress()), (5, 3));

    // The next gap's replay starts with a sequence and a malformed message still held.
    lab.publish(5);
    lab.publish(6);
    publish_malformed();
    tokio::time::sleep(STEP).await;
    yield_until("next gap replay asked", || lab.replays() == 3).await;
    lab.publish(6);
    yield_settled().await;
    assert_eq!((lab.read(), lab.loads.progress()), (9, 5));
    tokio::time::sleep(STEP).await;
    yield_until("all relayed", || lab.relay.counts().relayed == 7).await;
    yield_settled().await;
    assert_eq!(lab.relay.counts().live_duplicates, 2);
    assert_eq!(lab.loads.progress(), 5);
}
