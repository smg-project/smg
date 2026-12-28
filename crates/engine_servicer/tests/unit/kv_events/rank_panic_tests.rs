use engine_zmq_client::mock_engine::MOCK_DEADLINE;
use futures::{future::BoxFuture, StreamExt};
use tokio::{sync::mpsc, time::timeout};
use tonic::Code;

use super::*;

const PANIC: &str = "injected rank panic";

/// A publisher whose frames come off a channel; closing the channel panics the task that reads it.
struct ChannelSub(mpsc::UnboundedReceiver<FrameMessage>);

impl SubFrameStream for ChannelSub {
    fn recv(&mut self) -> BoxFuture<'_, Result<FrameMessage, String>> {
        Box::pin(async move {
            match self.0.recv().await {
                Some(frame) => Ok(frame),
                None => std::panic::panic_any(PANIC),
            }
        })
    }
}

#[derive(Default)]
struct ChannelTransport {
    publishers: Mutex<BTreeMap<String, ChannelSub>>,
    subscribed: AtomicU64,
}

impl ZmqFrameTransport for ChannelTransport {
    fn subscribe(
        &self,
        endpoint: &str,
        _topic: &str,
    ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>> {
        self.subscribed.fetch_add(1, Ordering::Relaxed);
        let publisher = self.publishers.lock().expect("lock").remove(endpoint);
        Box::pin(async move {
            publisher
                .map(|publisher| Box::new(publisher) as Box<dyn SubFrameStream>)
                .ok_or_else(|| Status::failed_precondition("subscribed twice"))
        })
    }

    fn open_replay(
        &self,
        _endpoint: &str,
        _from: u64,
    ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        Box::pin(async { Err("no replay socket".to_string()) })
    }
}

struct PanicLab {
    transport: Arc<ChannelTransport>,
    publishers: Vec<mpsc::UnboundedSender<FrameMessage>>,
    relay: Arc<KvEventRelay>,
}

async fn start_panic_lab(ranks: i32) -> PanicLab {
    let transport = Arc::new(ChannelTransport::default());
    let mut publishers = Vec::new();
    let mut sources = Vec::new();
    for rank in 0..ranks {
        let endpoint = format!("inproc://rank-{rank}");
        let (sender, receiver) = mpsc::unbounded_channel();
        transport
            .publishers
            .lock()
            .expect("lock")
            .insert(endpoint.clone(), ChannelSub(receiver));
        publishers.push(sender);
        sources.push(RankSource {
            rank,
            endpoint,
            replay_endpoint: None,
            topic: None,
        });
    }
    let relay = KvEventRelay::with_transport(
        RelayConfig::from_sources(sources, "kv"),
        None,
        Arc::clone(&transport) as Arc<dyn ZmqFrameTransport>,
    );
    relay.start();
    timeout(MOCK_DEADLINE, async {
        while !relay.subscribed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("every rank subscribed");
    PanicLab {
        transport,
        publishers,
        relay,
    }
}

fn frame(sequence: u64) -> FrameMessage {
    vec![
        bytes::Bytes::from_static(b"kv"),
        bytes::Bytes::copy_from_slice(&sequence.to_be_bytes()),
        golden::bytes(golden::BATCH2).into(),
    ]
}

async fn next(
    stream: &mut BoxStream<common::KvEventBatch>,
) -> Option<Result<common::KvEventBatch, Status>> {
    timeout(MOCK_DEADLINE, stream.next())
        .await
        .expect("the stream answers in time")
}

fn assert_down(status: &Status, rank: i32) {
    assert_eq!(status.code(), Code::FailedPrecondition, "{status}");
    let expected = format!("is down: rank {rank}'s task panicked: {PANIC}");
    assert!(status.message().contains(&expected), "{status}");
}

#[tokio::test(start_paused = true)]
async fn a_panicked_rank_ends_open_streams_and_refuses_later_ones() {
    for ranks in [1, 2] {
        let PanicLab {
            transport,
            mut publishers,
            relay,
        } = start_panic_lab(ranks).await;
        let request = common::SubscribeKvEventsRequest::default();
        let mut streams = [(); 2].map(|()| relay.subscribe(request).expect("a healthy relay"));

        let panicked = ranks - 1;
        let publisher = publishers.pop().expect("the last rank's publisher");
        publisher.send(frame(0)).expect("the rank reads");
        drop(publisher);

        for stream in &mut streams {
            let batch = next(stream).await.expect("open").expect("a batch");
            assert_eq!(
                (batch.dp_rank, batch.sequence_number),
                (Some(panicked), 0),
                "a batch relayed before the panic still arrives"
            );
            let status = next(stream).await.expect("open").expect_err("a status");
            assert_down(&status, panicked);
            assert!(next(stream).await.is_none(), "the status ends the stream");
        }
        assert!(relay.subscribed(), "a warm-up does not wait for the rank");

        let later = relay.subscribe(request).err().expect("a refusal");
        assert_down(&later, panicked);
        assert_eq!(
            transport.subscribed.load(Ordering::Relaxed),
            ranks as u64,
            "no rank is subscribed again"
        );

        drop(relay);
        for sibling in &publishers {
            timeout(MOCK_DEADLINE, sibling.closed())
                .await
                .expect("the other rank's task ends with the relay");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_subscriber_that_joins_during_the_panic_is_refused_or_ended() {
    for round in 0..256 {
        let mut lab = start_panic_lab(1).await;
        drop(lab.publishers.pop());
        for _ in 0..round * 8 {
            std::hint::spin_loop();
        }
        let status = match lab
            .relay
            .subscribe(common::SubscribeKvEventsRequest::default())
        {
            Ok(mut stream) => next(&mut stream)
                .await
                .expect("open")
                .expect_err("no batch was published"),
            Err(refused) => refused,
        };
        assert_down(&status, 0);
    }
}
