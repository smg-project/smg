use std::{
    pin::Pin,
    task::{Context, Poll, Waker},
};

use axum::body::Bytes;
use http_body_util::StreamBody;
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tonic::{
    codec::Codec as _,
    codegen::tokio_stream::{wrappers::ReceiverStream, Stream as _},
    Status, Streaming,
};
use tonic_prost::ProstCodec;

use super::*;
use crate::{
    document::AppliedSpec,
    service::{
        controller::{
            policy::generations::tests::{switched, RANDOM},
            principal::ReplicaIdentity,
            replication::{standby::synced_within, Batches},
        },
        proto::{
            replica_frame::Frame, replication_event::Event as Sent, ReplicationAck,
            ReplicationBatch,
        },
        protocol::{settings_digest, SpecState},
    },
};

const STANDBY: &str = "standby-0";

struct Replicated {
    elector: Elector,
    _standing: watch::Sender<ElectionObservation>,
    _role: watch::Sender<Option<u64>>,
    _stop: watch::Sender<bool>,
    shared: Arc<Shared>,
}

fn leader(replica_flags: Vec<u8>) -> Replicated {
    let mut elector = Elector::alone(IDENTITY, PATIENT).expect("valid settings");
    let place = LeasePlace::File("shared".into());
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (role, stop) = (watch::Sender::new(None), watch::Sender::new(false));
    let (_writer, lag) = Lag::new(synced_within(Duration::ZERO));
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (stood, stop.subscribe(), role.subscribe(), lag),
        bed::followed(journaled_from(&place, 0)),
        (Arc::new(StageRegistry::builtin()), &place),
        1,
    )
    .expect("the decider starts")
    .configured(Duration::from_secs(1), replica_flags);
    elector.lead_at(Instant::now());
    shared.store.set_term(1);
    Replicated {
        elector,
        _standing: standing,
        _role: role,
        _stop: stop,
        shared: Arc::new(shared),
    }
}

fn apply(shared: &Shared, document: &str) {
    shared
        .generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect("the document validates");
}

fn encode(frame: &proto::ReplicaFrame) -> Bytes {
    let size = u32::try_from(frame.encoded_len()).expect("a small frame");
    let mut bytes = vec![0];
    bytes.extend_from_slice(&size.to_be_bytes());
    frame.encode(&mut bytes).expect("a vector takes it");
    Bytes::from(bytes)
}

struct ReplicaStream {
    frames: mpsc::Sender<Result<http_body::Frame<Bytes>, Status>>,
    batches: Batches,
}

impl ReplicaStream {
    async fn open(shared: &Shared, hello: proto::ReplicaHello) -> Self {
        let (frames, sent) = mpsc::channel(4);
        let first = proto::ReplicaFrame {
            frame: Some(Frame::Hello(hello.clone())),
        };
        frames
            .try_send(Ok(http_body::Frame::data(encode(&first))))
            .expect("the stream takes the hello");
        let inbound = Streaming::new_request(
            ProstCodec::<ReplicationBatch, proto::ReplicaFrame>::default().decoder(),
            StreamBody::new(ReceiverStream::new(sent)),
            None,
            None,
        );
        let identity = ReplicaIdentity::Stated(hello.replica_id);
        let batches = shared
            .replication
            .replicate(&shared.floors, 1, &identity, Request::new(inbound), |h| {
                shared.compare_replica(h)
            })
            .await
            .expect("replicate opens")
            .into_inner();
        Self { frames, batches }
    }

    fn ack(&self, seq: u64) {
        let frame = proto::ReplicaFrame {
            frame: Some(Frame::Ack(ReplicationAck { seq })),
        };
        self.frames
            .try_send(Ok(http_body::Frame::data(encode(&frame))))
            .expect("the stream takes the ack");
    }

    fn poll(&mut self) -> Poll<Option<Result<ReplicationBatch, Status>>> {
        Pin::new(&mut self.batches).poll_next(&mut Context::from_waker(Waker::noop()))
    }

    fn next_batch(&mut self) -> ReplicationBatch {
        match self.poll() {
            Poll::Ready(Some(Ok(batch))) => batch,
            other => panic!("expected a batch, got {other:?}"),
        }
    }
}

fn hello(
    leader: &Replicated,
    place: Position,
    digest: Vec<u8>,
    copies: bool,
) -> proto::ReplicaHello {
    let take = leader.elector.observed().expect("take").take();
    proto::ReplicaHello {
        replica_id: STANDBY.to_owned(),
        last_applied_seq: place.seq,
        term_seen: 1,
        max_backlog: 0,
        last_applied_term: place.term,
        settings_digest: digest,
        rate_limit_copies: copies,
        last_applied_acquired_at_micros: take.stamp,
        last_applied_acquired_by: take.holder,
    }
}

#[tokio::test]
async fn a_replica_spec_mismatch_clears_when_log_replay_converges() {
    let leader = leader(vec![7]);
    tokio::time::pause();
    let metrics = leader.shared.metrics();
    let breaker = CircuitBreakerConfig::default();

    apply(&leader.shared, RANDOM);
    let first_digest = leader.shared.generations.standing().1;
    let at_gen1 = leader.shared.log.head();
    apply(&leader.shared, LEAST_LOAD);
    let gen2_seq = leader.shared.log.head().seq;
    assert!(gen2_seq > at_gen1.seq);

    let stale = settings_digest(SpecState::Running(first_digest), &breaker, &[7]);
    let mut stream =
        ReplicaStream::open(&leader.shared, hello(&leader, at_gen1, stale, false)).await;
    assert_eq!(metrics.settings_mismatches(), 1);

    let batch = stream.next_batch();
    assert_eq!(batch.first_seq, gen2_seq);
    assert!(matches!(
        batch.events.as_slice(),
        [proto::ReplicationEvent {
            event: Some(Sent::Generation(told)),
            ..
        }] if told.document.as_ref().is_some_and(|doc| doc.generation == 2)
    ));
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.ack(at_gen1.seq);
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.ack(gen2_seq);
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 0);

    drop(stream);
    assert_eq!(metrics.settings_mismatches(), 0);
}

#[tokio::test]
async fn a_replica_spec_mismatch_clears_when_snapshot_restore_converges() {
    let cases = [(false, leader(vec![7])), (true, leader(vec![7]))];
    tokio::time::pause();
    for (copies, leader) in cases {
        let metrics = leader.shared.metrics();
        let breaker = CircuitBreakerConfig::default();

        apply(&leader.shared, RANDOM);
        let first_digest = leader.shared.generations.standing().1;
        apply(&leader.shared, LEAST_LOAD);

        let stale = settings_digest(SpecState::Running(first_digest), &breaker, &[7]);
        let lost = Position { seq: 99, term: 1 };
        let mut stream =
            ReplicaStream::open(&leader.shared, hello(&leader, lost, stale, copies)).await;
        assert_eq!(metrics.settings_mismatches(), 1);

        let resync = stream.next_batch();
        assert!(resync.resync_required, "copies={copies}");
        let mut saw_doc = false;
        let cut_seq = loop {
            let batch = stream.next_batch();
            let part = batch.snapshot.expect("a snapshot part");
            if part
                .generation
                .as_ref()
                .and_then(|event| event.document.as_ref())
                .is_some_and(|doc| doc.generation == 2)
            {
                saw_doc = true;
            }
            if part.last {
                break batch.first_seq - 1;
            }
        };
        assert!(saw_doc, "copies={copies}");
        assert_eq!(metrics.settings_mismatches(), 1, "copies={copies}");

        stream.ack(cut_seq);
        assert!(stream.poll().is_pending());
        assert_eq!(metrics.settings_mismatches(), 0, "copies={copies}");

        drop(stream);
        assert_eq!(metrics.settings_mismatches(), 0, "copies={copies}");
    }
}

#[tokio::test]
async fn a_replica_spec_mismatch_waits_past_a_superseded_generation_without_document() {
    let leader = leader(vec![7]);
    tokio::time::pause();
    let metrics = leader.shared.metrics();
    let breaker = CircuitBreakerConfig::default();

    apply(&leader.shared, RANDOM);
    let first_digest = leader.shared.generations.standing().1;
    let at_gen1 = leader.shared.log.head();
    apply(&leader.shared, LEAST_LOAD);
    let gen2_seq = leader.shared.log.head().seq;
    apply(&leader.shared, &switched(Some(false), Some(false)));
    let gen3_seq = leader.shared.log.head().seq;

    let stale = settings_digest(SpecState::Running(first_digest), &breaker, &[7]);
    let mut joined = hello(&leader, at_gen1, stale, false);
    joined.max_backlog = 1;
    let mut stream = ReplicaStream::open(&leader.shared, joined).await;
    assert_eq!(metrics.settings_mismatches(), 1);

    let first = stream.next_batch();
    assert_eq!(first.first_seq, gen2_seq);
    assert!(matches!(
        first.events.as_slice(),
        [proto::ReplicationEvent {
            event: Some(Sent::Generation(told)),
            ..
        }] if told.document.is_none()
    ));

    stream.ack(gen2_seq);
    let second = stream.next_batch();
    assert_eq!(second.first_seq, gen3_seq);
    assert!(matches!(
        second.events.as_slice(),
        [proto::ReplicationEvent {
            event: Some(Sent::Generation(told)),
            ..
        }] if told.document.as_ref().is_some_and(|doc| doc.generation == 3)
    ));
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.ack(gen3_seq);
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 0);
}

#[tokio::test]
async fn a_replica_non_spec_mismatch_stays_after_replication_converges() {
    let leader = leader(vec![7]);
    tokio::time::pause();
    let metrics = leader.shared.metrics();
    let breaker = CircuitBreakerConfig::default();

    apply(&leader.shared, RANDOM);
    let first_digest = leader.shared.generations.standing().1;
    let at_gen1 = leader.shared.log.head();
    apply(&leader.shared, LEAST_LOAD);
    let gen2_seq = leader.shared.log.head().seq;

    let wrong = settings_digest(SpecState::Running(first_digest), &breaker, &[9]);
    let mut stream =
        ReplicaStream::open(&leader.shared, hello(&leader, at_gen1, wrong, false)).await;
    assert_eq!(metrics.settings_mismatches(), 1);

    let _batch = stream.next_batch();
    stream.ack(gen2_seq);
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 1);

    drop(stream);
    assert_eq!(metrics.settings_mismatches(), 0);
}

#[tokio::test]
async fn a_replica_spec_mismatch_waits_for_a_later_standing_generation_to_be_acknowledged() {
    let leader = leader(vec![7]);
    tokio::time::pause();
    let metrics = leader.shared.metrics();
    let breaker = CircuitBreakerConfig::default();

    apply(&leader.shared, RANDOM);
    let first_digest = leader.shared.generations.standing().1;
    let at_gen1 = leader.shared.log.head();
    apply(&leader.shared, LEAST_LOAD);
    let gen2_seq = leader.shared.log.head().seq;

    let stale = settings_digest(SpecState::Running(first_digest), &breaker, &[7]);
    let mut stream =
        ReplicaStream::open(&leader.shared, hello(&leader, at_gen1, stale, false)).await;
    assert_eq!(metrics.settings_mismatches(), 1);

    let first = stream.next_batch();
    assert_eq!(first.first_seq, gen2_seq);
    assert!(matches!(
        first.events.as_slice(),
        [proto::ReplicationEvent {
            event: Some(Sent::Generation(told)),
            ..
        }] if told.document.as_ref().is_some_and(|doc| doc.generation == 2)
    ));

    apply(&leader.shared, &switched(Some(false), Some(false)));
    let gen3_seq = leader.shared.log.head().seq;

    stream.ack(gen2_seq);
    let second = stream.next_batch();
    assert_eq!(second.first_seq, gen3_seq);
    assert!(matches!(
        second.events.as_slice(),
        [proto::ReplicationEvent {
            event: Some(Sent::Generation(told)),
            ..
        }] if told.document.as_ref().is_some_and(|doc| doc.generation == 3)
    ));
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.ack(gen3_seq);
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 0);
}

#[tokio::test]
async fn a_replica_mismatch_on_an_initially_unknown_spec_clears_once_the_leader_enters_it() {
    let leader = leader(vec![7]);
    tokio::time::pause();
    let metrics = leader.shared.metrics();
    let breaker = CircuitBreakerConfig::default();

    apply(&leader.shared, RANDOM);
    let at_gen1 = leader.shared.log.head();
    let read = Format::Yaml.read(LEAST_LOAD.as_bytes()).expect("valid");
    let unknown_digest = AppliedSpec::validate(&read).expect("valid").digest();

    let unknown = settings_digest(SpecState::Running(unknown_digest), &breaker, &[7]);
    let mut stream =
        ReplicaStream::open(&leader.shared, hello(&leader, at_gen1, unknown, false)).await;
    assert_eq!(metrics.settings_mismatches(), 1);
    assert!(stream.poll().is_pending());

    apply(&leader.shared, LEAST_LOAD);
    let gen2_seq = leader.shared.log.head().seq;
    let batch = stream.next_batch();
    assert_eq!(batch.first_seq, gen2_seq);
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.ack(gen2_seq);
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 0);
}
