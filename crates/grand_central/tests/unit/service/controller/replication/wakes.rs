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
    async fn open(leader: &Leader, source: &Replication, place: Position, copies: bool) -> Self {
        let (frames, sent) = mpsc::channel(1);
        let hello = proto::ReplicaFrame {
            frame: Some(Frame::Hello(proto::ReplicaHello {
                replica_id: STANDBY.to_owned(),
                last_applied_seq: place.seq,
                term_seen: leader.term,
                last_applied_term: place.term,
                rate_limit_copies: copies,
                ..Default::default()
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
        leader
            .feed
            .start(leader.role.subscribe(), Arc::clone(&leader.store));
        tokio::task::yield_now().await;
        let batches = source
            .replicate(
                &Floors::default(),
                leader.term,
                &standby_identity(),
                inbound,
                |_| None,
            )
            .await
            .expect("the stream opens");
        assert_eq!(batches.metadata().contains_key(RATE_LIMIT_COPIES), copies);
        Self {
            _frames: frames,
            batches: batches.into_inner(),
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

/// The paused clock moved to the first whole millisecond past the take.
async fn to_the_take(leader: &Leader) {
    let gap = leader
        .at
        .saturating_duration_since(tokio::time::Instant::now().into_std());
    let whole = Duration::from_secs(gap.as_secs())
        + Duration::from_millis(u64::from(gap.subsec_millis()) + 1);
    tokio::time::advance(whole).await;
}

/// No wake between writes and heartbeats; a burst is one wake and one batch.
#[tokio::test(start_paused = true)]
async fn an_idle_stream_is_woken_by_a_write_and_its_beat_alone() {
    let leader = Leader::leading();
    leader.writes(1);
    to_the_take(&leader).await;
    let head = leader.log.head();
    let mut stream = Driven::open(&leader, &leader.replication(), head, true).await;
    assert!(
        stream.poll().is_pending(),
        "a standby at the head is sent nothing"
    );

    let woken = stream.idle_for(Duration::from_millis(500)).await;
    assert_eq!(woken, 0, "an idle stream was woken");

    // A burst of three writes wakes the stream once, from the feed's task.
    let mut told = leader.feed.moved();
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
    assert_eq!(stream.woken(), 0, "the writer woke the stream itself");
    tokio::time::timeout(BEAT, told.changed())
        .await
        .expect("the feed's task tells the burst")
        .expect("the feed lives");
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

#[tokio::test(start_paused = true)]
async fn the_beat_sends_changed_spending_without_a_worker_write() {
    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    to_the_take(&leader).await;
    let mut stream = Driven::open(&leader, &source, leader.log.head(), true).await;
    let Poll::Ready(Some(Ok(first))) = stream.poll() else {
        panic!("the baseline");
    };
    assert_eq!(first.events.len(), 2);
    assert!(stream.poll().is_pending());
    assert!(rate_limits::passes(&leader.store, 7, 0, leader.at));
    assert_eq!(leader.log.head().seq, first.head_seq);
    tokio::time::advance(BEAT).await;
    let Poll::Ready(Some(Ok(next))) = stream.poll() else {
        panic!("the changed limit");
    };
    assert_eq!(next.events.len(), 1);
    let Some(Sent::RateLimits(copy)) = &next.events[0].event else {
        panic!("the tenant copy");
    };
    assert_eq!(copy.tenant_fingerprints, [7]);
}

/// The role's word ends an idle stream whose lead ended, with no tick.
#[tokio::test(start_paused = true)]
async fn an_idle_stream_ends_at_the_roles_word_where_the_lead_ends() {
    let mut leader = Leader::leading();
    to_the_take(&leader).await;
    let head = leader.log.head();
    let mut stream = Driven::open(&leader, &leader.replication(), head, false).await;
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

/// A stream waiting for restore room is woken when a restore ends.
#[tokio::test(start_paused = true)]
async fn a_stream_waiting_for_restore_room_is_woken_when_a_restore_ends() {
    let leader = Leader::leading();
    leader.writes(3);
    to_the_take(&leader).await;
    let source = leader.replication();
    let mut held: Vec<_> = (0..4)
        .map(|_| {
            source
                .restore(leader.term, || leader.at, false)
                .expect("the term is served")
        })
        .collect();
    assert!(held.iter().all(Option::is_some));
    let mut stream = Driven::open(&leader, &source, past_the_head(&leader), false).await;
    match stream.poll() {
        Poll::Ready(Some(Ok(word))) => assert!(word.resync_required),
        other => panic!("the word to re-sync, not {other:?}"),
    }
    assert!(stream.poll().is_pending(), "no room for the cut");
    drop(held.pop());
    assert_eq!(stream.woken(), 1, "a restore's end wakes the stream");
    match stream.poll() {
        Poll::Ready(Some(Ok(part))) => assert!(part.snapshot.is_some()),
        other => panic!("the snapshot's first part, not {other:?}"),
    }
}

/// A restore's end leaves a caught-up stream asleep.
#[tokio::test(start_paused = true)]
async fn a_restores_end_leaves_a_caught_up_stream_asleep() {
    let leader = Leader::leading();
    leader.writes(1);
    to_the_take(&leader).await;
    let source = leader.replication();
    let held = source
        .restore(leader.term, || leader.at, false)
        .expect("the term is served")
        .expect("a restore holds a slot");
    let mut stream = Driven::open(&leader, &source, leader.log.head(), false).await;
    assert!(
        stream.poll().is_pending(),
        "a caught-up standby is sent nothing"
    );
    drop(held);
    assert_eq!(stream.woken(), 0, "a restore's end woke a caught-up stream");
}
