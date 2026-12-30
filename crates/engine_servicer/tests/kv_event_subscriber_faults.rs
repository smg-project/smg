//! A slow subscriber of a relay over two ranks that the history must not refill: one rank's window
//! has rolled past it, or the relay has lost a rank.

#![expect(
    clippy::expect_used,
    reason = "a test that stops on a broken setup or a stream that does not answer"
)]

use std::{sync::Arc, time::Duration};

use engine_servicer::kv_events::{
    KvEventRelay, RankSource, RelayConfig, DEFAULT_HISTORY_BATCHES, DEFAULT_HISTORY_BYTES,
};
use futures::{stream::BoxStream, StreamExt};
use serde_json::json;
use smg_grpc_client::common_proto::{KvEventBatch, SubscribeKvEventsRequest};
use tokio::{
    net::{TcpListener, TcpStream},
    task::yield_now,
    time::timeout,
};
use tonic::{Code, Status};
use zeromq::{prelude::*, PubSocket, ZmqMessage};

/// More than the 4,096 batches the relay's live channel holds, so a stream that reads none lags.
const PAST_LIVE_CHANNEL: u64 = 5_000;
const DEADLINE: Duration = Duration::from_secs(30);

type Stream = BoxStream<'static, Result<KvEventBatch, Status>>;

struct Publisher {
    socket: PubSocket,
    endpoint: String,
    next_sequence: u64,
}

impl Publisher {
    async fn bind() -> Self {
        let mut socket = PubSocket::new();
        let endpoint = socket
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string();
        Self {
            socket,
            endpoint,
            next_sequence: 0,
        }
    }

    async fn send(&mut self, sequence: u64) {
        let payload = rmp_serde::to_vec(&json!([1.0, [], 0])).expect("encodes");
        let mut message = ZmqMessage::from(b"kv".to_vec());
        message.push_back(sequence.to_be_bytes().to_vec().into());
        message.push_back(payload.into());
        self.socket.send(message).await.expect("publish");
    }

    async fn publish(&mut self) {
        self.send(self.next_sequence).await;
        self.next_sequence += 1;
    }

    /// Repeats sequence 0 until the relay's subscription is there to take it.
    async fn join(&mut self, relay: &KvEventRelay) {
        let before = relay.counts().relayed;
        let joined = async {
            while relay.counts().relayed == before {
                self.send(0).await;
                yield_now().await;
            }
        };
        timeout(DEADLINE, joined)
            .await
            .expect("the relay joins the publisher");
        self.next_sequence = 1;
    }
}

fn start_relay(endpoints: [&str; 2], history_batches: usize) -> Arc<KvEventRelay> {
    let relay = KvEventRelay::new(RelayConfig {
        sources: (0..)
            .zip(endpoints)
            .map(|(rank, endpoint)| RankSource {
                rank,
                endpoint: endpoint.to_string(),
                replay_endpoint: None,
                topic: None,
            })
            .collect(),
        topic: "kv".to_string(),
        history_batches,
        history_bytes: DEFAULT_HISTORY_BYTES,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: Duration::from_millis(100),
        heartbeat_interval: Duration::from_secs(1),
        heartbeat_backoff: Duration::from_secs(5),
    });
    relay.start();
    relay
}

fn subscribe(relay: &KvEventRelay) -> Stream {
    relay
        .subscribe(SubscribeKvEventsRequest::default())
        .expect("a healthy relay")
}

async fn next(stream: &mut Stream) -> Option<Result<(Option<i32>, u64), Status>> {
    let item = timeout(DEADLINE, stream.next())
        .await
        .expect("the stream answers in time");
    item.map(|batch| batch.map(|batch| (batch.dp_rank, batch.sequence_number)))
}

async fn read(stream: &mut Stream) -> (Option<i32>, u64) {
    next(stream).await.expect("open").expect("a batch")
}

/// The status that is the stream's very next item, with nothing after it.
async fn read_end(stream: &mut Stream) -> Status {
    let status = next(stream)
        .await
        .expect("a status before the end")
        .expect_err("a status and no further batch");
    assert!(next(stream).await.is_none(), "the status ends the stream");
    status
}

async fn accept(listener: &TcpListener) -> TcpStream {
    let accepted = timeout(DEADLINE, listener.accept())
        .await
        .expect("the relay dials in time");
    accepted.expect("accepts").0
}

#[tokio::test]
async fn a_stream_behind_one_ranks_window_ends_though_the_other_rank_could_be_refilled() {
    let mut quiet = Publisher::bind().await;
    let mut busy = Publisher::bind().await;
    let relay = start_relay([&quiet.endpoint, &busy.endpoint], 8);
    quiet.join(&relay).await;
    busy.join(&relay).await;
    let mut fast = subscribe(&relay);
    let mut slow = subscribe(&relay);
    for stream in [&mut fast, &mut slow] {
        assert_eq!(read(stream).await, (Some(0), 0));
        assert_eq!(read(stream).await, (Some(1), 0));
    }

    quiet.publish().await;
    assert_eq!(read(&mut fast).await, (Some(0), 1));
    for sequence in 1..=PAST_LIVE_CHANNEL {
        busy.publish().await;
        assert_eq!(read(&mut fast).await, (Some(1), sequence));
    }

    let status = read_end(&mut slow).await;
    assert_eq!(status.code(), Code::DataLoss, "{status}");
    assert_eq!(relay.counts().subscribers_lagged, 1);

    quiet.publish().await;
    assert_eq!(read(&mut fast).await, (Some(0), 2));
    busy.publish().await;
    assert_eq!(read(&mut fast).await, (Some(1), PAST_LIVE_CHANNEL + 1));
}

#[tokio::test]
async fn a_lagged_stream_ends_with_the_relays_failure_after_its_notice_left_the_channel() {
    let mut surviving = Publisher::bind().await;
    // It accepts and never answers, which holds the other rank in its handshake.
    let silent = TcpListener::bind("127.0.0.1:0").await.expect("binds");
    let silent_endpoint = format!("tcp://{}", silent.local_addr().expect("bound"));
    // The window keeps every batch below, so only the failure stands against a refill.
    let relay = start_relay(
        [&surviving.endpoint, &silent_endpoint],
        DEFAULT_HISTORY_BATCHES,
    );
    // The relay tries the port with a plain connection before the handshake's own.
    drop(accept(&silent).await);
    let handshake = accept(&silent).await;
    surviving.join(&relay).await;
    let mut fast = subscribe(&relay);
    let mut slow = subscribe(&relay);
    for stream in [&mut fast, &mut slow] {
        assert_eq!(read(stream).await, (Some(0), 0));
    }

    // Ahead of the failure in the channel: `slow` reads it first unless it lagged.
    surviving.publish().await;
    assert_eq!(read(&mut fast).await, (Some(0), 1));
    drop(handshake);
    let failure = read_end(&mut fast).await;
    assert_eq!(failure.code(), Code::FailedPrecondition, "{failure}");
    assert!(failure.message().contains(&silent_endpoint), "{failure}");

    for _ in 0..PAST_LIVE_CHANNEL {
        surviving.publish().await;
    }
    let relayed = async {
        while relay.counts().relayed < surviving.next_sequence {
            yield_now().await;
        }
    };
    timeout(DEADLINE, relayed)
        .await
        .expect("the surviving rank is still relayed");

    let status = read_end(&mut slow).await;
    assert_eq!(status.code(), failure.code(), "{status}");
    assert_eq!(status.message(), failure.message());
}
