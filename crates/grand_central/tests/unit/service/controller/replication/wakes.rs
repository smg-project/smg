//! What wakes an idle stream: a watched write, the role's word, its beat.

use std::task::{Wake, Waker};

use axum::body::Bytes;
use http_body_util::StreamBody;
use tokio::sync::mpsc;
use tonic::{codec::Codec as _, codegen::tokio_stream::wrappers::ReceiverStream};
use tonic_prost::ProstCodec;

use super::*;

#[derive(Default)]
struct Counted(AtomicUsize);

impl Wake for Counted {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// One `Replicate` stream polled by the case with a waker that counts.
struct Driven {
    _frames: mpsc::Sender<Result<http_body::Frame<Bytes>, Status>>,
    batches: Batches,
    wakes: Arc<Counted>,
}

impl Driven {
    async fn open(leader: &Leader, place: Position) -> Self {
        let (frames, sent) = mpsc::channel(1);
        let hello = proto::ReplicaFrame {
            frame: Some(Frame::Hello(proto::ReplicaHello {
                replica_id: STANDBY.to_owned(),
                last_applied_seq: place.seq,
                term_seen: leader.term,
                max_backlog: 0,
                last_applied_term: place.term,
            })),
        };
        let size = u32::try_from(hello.encoded_len()).expect("a small frame");
        let mut bytes = vec![0];
        bytes.extend_from_slice(&size.to_be_bytes());
        hello.encode(&mut bytes).expect("a vector takes it");
        frames
            .try_send(Ok(http_body::Frame::data(Bytes::from(bytes))))
            .expect("the stream takes the hello");
        let inbound = Streaming::new_request(
            ProstCodec::<proto::ReplicationBatch, proto::ReplicaFrame>::default().decoder(),
            StreamBody::new(ReceiverStream::new(sent)),
            None,
            None,
        );
        let batches = leader
            .replication()
            .replicate(&Floors::default(), leader.term, STANDBY, inbound)
            .await
            .expect("the stream opens");
        Self {
            _frames: frames,
            batches,
            wakes: Arc::default(),
        }
    }

    fn woken(&self) -> usize {
        self.wakes.0.load(Ordering::Relaxed)
    }

    fn poll(&mut self) -> Poll<Option<Item>> {
        let waker = Waker::from(Arc::clone(&self.wakes));
        Pin::new(&mut self.batches).poll_next(&mut Context::from_waker(&waker))
    }

    /// The wakes in `span`, the stream polled at each as its task is.
    async fn idle_for(&mut self, span: Duration) -> usize {
        let step = Duration::from_millis(10);
        let begun = self.woken();
        let mut seen = begun;
        let mut gone = Duration::ZERO;
        while gone < span {
            tokio::time::advance(step).await;
            gone += step;
            if self.woken() > seen {
                seen = self.woken();
                assert!(self.poll().is_pending(), "a batch at {gone:?}");
            }
        }
        self.woken() - begun
    }
}

/// No wake between writes and heartbeats; a burst is one wake and one batch.
#[tokio::test(start_paused = true)]
async fn an_idle_stream_is_woken_by_a_write_and_its_beat_alone() {
    let leader = Leader::leading();
    leader.writes(1);
    // Past the take: the paused clock starts where the runtime was built.
    tokio::time::advance(Duration::from_millis(50)).await;
    let head = leader.log.head();
    let mut stream = Driven::open(&leader, head).await;
    assert!(
        stream.poll().is_pending(),
        "a standby at the head is sent nothing"
    );

    let woken = stream.idle_for(Duration::from_millis(500)).await;
    assert_eq!(woken, 0, "an idle stream was woken");

    // A burst of three writes wakes the stream once, with no tick.
    for n in 0..3 {
        let key = format!("http://b{n}:8000");
        leader.registers(WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            models: vec!["m".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        });
    }
    assert_eq!(stream.woken(), 1, "a burst is one wake");
    let sent = match stream.poll() {
        Poll::Ready(Some(Ok(batch))) => batch,
        other => panic!("the burst's batch, not {other:?}"),
    };
    let after = leader.log.head();
    assert_eq!(sent.first_seq, head.seq + 1);
    assert_eq!(
        sent.first_seq + sent.events.len() as u64 - 1,
        after.seq,
        "one batch holds the burst"
    );
    assert!(stream.poll().is_pending(), "nothing follows the burst");

    // The heartbeat a beat after the batch, and no wake before it.
    let woken = stream.idle_for(BEAT - Duration::from_millis(10)).await;
    assert_eq!(woken, 0, "a wake ahead of the heartbeat");
    tokio::time::advance(Duration::from_millis(10)).await;
    assert_eq!(stream.woken(), 2, "the heartbeat's wake");
    match stream.poll() {
        Poll::Ready(Some(Ok(beat))) => {
            assert!(beat.events.is_empty());
            assert_eq!((beat.first_seq, beat.head_seq), (after.seq + 1, after.seq));
        }
        other => panic!("the heartbeat, not {other:?}"),
    }
}

/// The role's word ends an idle stream whose lead ended, with no tick.
#[tokio::test(start_paused = true)]
async fn an_idle_stream_ends_at_the_roles_word_where_the_lead_ends() {
    let mut leader = Leader::leading();
    tokio::time::advance(Duration::from_millis(50)).await;
    let head = leader.log.head();
    let mut stream = Driven::open(&leader, head).await;
    assert!(
        stream.poll().is_pending(),
        "a standby at the head is sent nothing"
    );
    let released = leader.elector.step_down(None, Instant::now());
    assert!(released.expect("the release"));
    leader.role.send_replace(None);
    assert_eq!(stream.woken(), 1, "the role's word wakes the stream");
    match stream.poll() {
        Poll::Ready(Some(Err(ended))) => assert_eq!(ended.code(), Code::Aborted),
        other => panic!("the stream's end, not {other:?}"),
    }
}
