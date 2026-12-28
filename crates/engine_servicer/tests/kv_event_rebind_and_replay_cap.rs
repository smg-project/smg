//! A KV-event publisher that rebinds its ports and counts on, and a replay that reaches its page
//! bound, both over real ZMQ sockets.
#![expect(
    clippy::expect_used,
    reason = "a test that stops on a broken setup or a stream that ends early"
)]

use std::{mem, sync::Arc, time::Duration};

use bytes::Bytes;
use engine_servicer::kv_events::{KvEventRelay, RankSource, RelayConfig, RelayCounts};
use futures::{stream::BoxStream, FutureExt, StreamExt};
use serde_json::json;
use smg_grpc_client::common_proto::{kv_cache_event::Data, KvEventBatch, SubscribeKvEventsRequest};
use tokio::time::timeout;
use tonic::Status;
use zeromq::{prelude::*, PubSocket, RouterSocket, ZmqMessage};

type Stream = BoxStream<'static, Result<KvEventBatch, Status>>;

const DEADLINE: Duration = Duration::from_secs(30);
/// A replay's time budget is four of these, longer than [`DEADLINE`], so only the page bound can
/// cut a replay short here.
const REPLAY_TIMEOUT: Duration = Duration::from_secs(10);
const RESEND_AFTER: Duration = Duration::from_millis(20);
/// Fewer than either test relays, so its last subscriber is served a snapshot.
const HISTORY_BATCHES: usize = 4;
const MAX_REPLAY_PAGES: u64 = 64;
const END_SEQUENCE: u64 = u64::MAX;

fn block_of(sequence: u64) -> i64 {
    1_000 + sequence as i64
}

fn message<const N: usize>(frames: [&[u8]; N]) -> ZmqMessage {
    let frames = frames.map(Bytes::copy_from_slice).to_vec();
    ZmqMessage::try_from(frames).expect("a message has frames")
}

/// An engine's publisher: a PUB socket, and a ROUTER that answers from every batch made so far.
struct Publisher {
    live: PubSocket,
    replay: RouterSocket,
    endpoints: [String; 2],
    payloads: Vec<Vec<u8>>,
    /// Batches a replay answer brings before it skips one, as a full send queue does.
    burst: usize,
    asked_from: Vec<u64>,
    /// The relay reads the live socket, so a batch sent once arrives.
    joined: bool,
}

impl Publisher {
    async fn bind(burst: usize) -> Self {
        let mut publisher = Self {
            live: PubSocket::new(),
            replay: RouterSocket::new(),
            endpoints: ["tcp://127.0.0.1:0", "tcp://127.0.0.1:0"].map(String::from),
            payloads: Vec::new(),
            burst,
            asked_from: Vec::new(),
            joined: false,
        };
        publisher.open().await;
        publisher
    }

    async fn open(&mut self) {
        let [live, replay] = &mut self.endpoints;
        *live = self.live.bind(live).await.expect("PUB binds").to_string();
        let bound = self.replay.bind(replay).await.expect("ROUTER binds");
        *replay = bound.to_string();
    }

    /// New sockets on the same ports. Sends the last batch again until the relay counts a duplicate,
    /// so it has joined them, then makes `made_while_down` batches that it is not sent.
    async fn rebind(&mut self, made_while_down: u64, relay: &KvEventRelay) {
        let live = mem::replace(&mut self.live, PubSocket::new());
        let replay = mem::replace(&mut self.replay, RouterSocket::new());
        live.close().await;
        replay.close().await;
        self.open().await;
        let before = relay.counts().live_duplicates;
        let rejoin = async {
            while relay.counts().live_duplicates == before {
                self.send_last().await;
                self.answer_requests().await;
            }
        };
        let rejoined = timeout(DEADLINE, rejoin).await;
        assert!(rejoined.is_ok(), "{:?}", relay.counts());
        self.make(made_while_down);
    }

    /// Adds batches to what a replay can bring, and sends none live.
    fn make(&mut self, batches: u64) {
        for _ in 0..batches {
            let sequence = self.payloads.len() as u64;
            let batch = json!([sequence as f64, [{
                "type": "BlockStored",
                "block_hashes": [block_of(sequence)],
                "parent_block_hash": null,
                "token_ids": [1, 2],
                "block_size": 2,
                "lora_id": null,
                "medium": "GPU",
            }], 0]);
            let payload = rmp_serde::to_vec_named(&batch).expect("encodes");
            self.payloads.push(payload);
        }
    }

    async fn send_last(&mut self) {
        let sequence = self.payloads.len() as u64 - 1;
        let payload = self.payloads.last().expect("a batch");
        let frames = message([b"kv", &sequence.to_be_bytes(), payload]);
        self.live.send(frames).await.expect("publish");
    }

    /// Sends one more batch: once, or until it arrives where the relay has not joined yet (a
    /// subscription lands a moment after its connect). Answers requests until the cursor is there.
    async fn publish(&mut self, relay: &KvEventRelay) {
        self.make(1);
        let made = self.payloads.len() as u64;
        let behind = || {
            let counts = relay.counts();
            counts.relayed + counts.gap_batches_lost < made
        };
        let run = async {
            let mut send = true;
            while behind() {
                if send {
                    self.send_last().await;
                }
                send = !self.joined;
                self.answer_requests().await;
            }
        };
        let relayed = timeout(DEADLINE, run).await;
        assert!(relayed.is_ok(), "{made} made, {:?}", relay.counts());
        self.joined = true;
    }

    /// Answers replay requests until none comes for [`RESEND_AFTER`].
    async fn answer_requests(&mut self) {
        while let Ok(request) = timeout(RESEND_AFTER, self.replay.recv()).await {
            self.answer(request.expect("a request")).await;
        }
    }

    async fn answer(&mut self, request: ZmqMessage) {
        let identity = request.get(0).expect("an identity");
        let from = request.get(2).expect("a start").as_ref();
        let from = u64::from_be_bytes(from.try_into().expect("8 bytes"));
        self.asked_from.push(from);
        let mut held = from..self.payloads.len() as u64;
        let mut replies: Vec<u64> = held.by_ref().take(self.burst).collect();
        let dropped = held.next();
        replies.extend(dropped.map_or(Some(END_SEQUENCE), |_| held.next()));
        for sequence in replies {
            let payload = self.payloads.get(sequence as usize).map_or(&[][..], |p| p);
            let reply = message([identity, b"", &sequence.to_be_bytes(), payload]);
            // One thread, so the relay cannot hang up before its whole answer is queued.
            let sent = self.replay.send(reply).await;
            sent.expect("the relay is there for every reply");
        }
    }
}

/// A relay that holds a publisher's batch 0, and a subscriber that has read it.
async fn joined(burst: usize) -> (Publisher, Arc<KvEventRelay>, Stream) {
    let mut publisher = Publisher::bind(burst).await;
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint: publisher.endpoints[0].clone(),
            replay_endpoint: Some(publisher.endpoints[1].clone()),
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches: HISTORY_BATCHES,
        history_bytes: 1 << 20,
        replay_timeout: REPLAY_TIMEOUT,
        replay_idle: REPLAY_TIMEOUT,
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    relay.start();
    let start = timeout(DEADLINE, publisher.replay.recv()).await;
    let start = start.expect("the start replay is asked for");
    publisher.answer(start.expect("a request")).await;
    publisher.publish(&relay).await;
    let mut stream = subscribe(&relay);
    assert_eq!(read(&mut stream, 1).await, [(0, true)]);
    (publisher, relay, stream)
}

fn subscribe(relay: &KvEventRelay) -> Stream {
    let from_zero = SubscribeKvEventsRequest::default();
    relay.subscribe(from_zero).expect("subscribes")
}

async fn next(stream: &mut Stream) -> KvEventBatch {
    let item = timeout(DEADLINE, stream.next()).await;
    let item = item.expect("a batch in time").expect("an open stream");
    item.expect("no status")
}

fn stored(batch: &KvEventBatch) -> Vec<i64> {
    let stores = batch.events.iter().filter_map(|event| match &event.data {
        Some(Data::Stored(stored)) => Some(&stored.blocks),
        _ => None,
    });
    stores.flatten().map(|block| block.block_hash).collect()
}

/// The next `count` batches: each one's sequence, and whether it is marked replayed.
async fn read(stream: &mut Stream, count: usize) -> Vec<(u64, bool)> {
    let mut seen = Vec::new();
    for _ in 0..count {
        let batch = next(stream).await;
        assert_eq!(stored(&batch), [block_of(batch.sequence_number)]);
        seen.push((batch.sequence_number, batch.replayed));
    }
    seen
}

/// The blocks a new subscriber gets, and how many batches its snapshot says are unknown.
async fn snapshot(relay: &KvEventRelay) -> (Vec<i64>, u64) {
    let batch = next(&mut subscribe(relay)).await;
    let marker = batch.snapshot.as_ref().expect("a snapshot");
    assert_eq!((marker.index, marker.count), (0, 1), "one chunk");
    let mut blocks = stored(&batch);
    blocks.sort_unstable();
    (blocks, marker.unknown_before)
}

/// The counts without the live duplicates, which [`Publisher`] makes by sending again.
fn counts(relay: &KvEventRelay) -> RelayCounts {
    RelayCounts {
        live_duplicates: 0,
        ..relay.counts()
    }
}

#[tokio::test]
async fn a_publisher_that_rebinds_and_counts_on_is_rejoined_without_a_restart() {
    let (mut publisher, relay, mut open) = joined(usize::MAX).await;
    let incarnation = relay.incarnation();

    publisher.rebind(0, &relay).await;
    publisher.publish(&relay).await;
    publisher.publish(&relay).await;
    assert_eq!(
        publisher.asked_from,
        [0],
        "no gap, so no replay after the start"
    );
    assert_eq!(read(&mut open, 2).await, [(1, false), (2, false)]);

    publisher.rebind(3, &relay).await;
    publisher.publish(&relay).await;
    publisher.publish(&relay).await;
    assert_eq!(
        publisher.asked_from,
        [0, 3],
        "one replay, from the gap's start"
    );
    let after = [(3, true), (4, true), (5, true), (6, false), (7, false)];
    assert_eq!(read(&mut open, after.len()).await, after);

    let blocks: Vec<i64> = (0..=7).map(block_of).collect();
    assert_eq!(snapshot(&relay).await, (blocks, 0));
    assert!(open.next().now_or_never().is_none(), "open, all read");
    assert_eq!(relay.incarnation(), incarnation);
    let expected = RelayCounts {
        relayed: 8,
        publisher_gaps: 1,
        gap_batches_recovered: 3,
        served_from_history: 1,
        served_snapshots: 1,
        snapshots_built: 1,
        ..RelayCounts::default()
    };
    assert_eq!(counts(&relay), expected);
}

#[tokio::test]
async fn a_replay_ends_at_its_64th_page_and_live_batches_go_on() {
    for (burst, lost) in [(1, 0), (2, 3)] {
        let (mut publisher, relay, mut open) = joined(burst).await;
        let recovered = MAX_REPLAY_PAGES * burst as u64;
        let missed = recovered + lost;
        publisher.make(missed);
        publisher.publish(&relay).await;
        publisher.publish(&relay).await;
        let pages = (1..=recovered).step_by(burst);
        let asked: Vec<u64> = [0].into_iter().chain(pages).collect();
        assert_eq!(
            publisher.asked_from, asked,
            "the start replay, then each page, {lost} lost"
        );

        let replayed = (1..=recovered).map(|sequence| (sequence, true));
        let live = [(missed + 1, false), (missed + 2, false)];
        let after: Vec<(u64, bool)> = replayed.chain(live).collect();
        assert_eq!(read(&mut open, after.len()).await, after, "{lost} lost");

        let held = [0].into_iter().chain(after.iter().map(|(at, _)| *at));
        let blocks: Vec<i64> = held.map(block_of).collect();
        assert_eq!(snapshot(&relay).await, (blocks, lost));
        assert!(open.next().now_or_never().is_none(), "open, all read");
        let expected = RelayCounts {
            relayed: 1 + recovered + 2,
            publisher_gaps: 1,
            gap_batches_recovered: recovered,
            gap_batches_lost: lost,
            served_from_history: 1,
            served_snapshots: 1,
            snapshots_built: 1,
            ..RelayCounts::default()
        };
        assert_eq!(counts(&relay), expected);
    }
}
