//! `Replicate` stream tests cover resume positions, refusals and termination.

use std::{convert::Infallible, path::Path, time::Duration};

use prost::Message as _;
use smg_grand_central::{
    service::{
        controller::LeasePlace,
        elector::{FileLease, LeaseBackend, LeaseRecord},
        proto::{
            self, replica_frame::Frame, replication_event::Event as Sent, worker_event::Event,
        },
    },
    store::WorkerFacts,
};
use tokio::{sync::mpsc, task::JoinSet};
use tonic::{codegen::tokio_stream::wrappers::ReceiverStream, Code};

use crate::{
    cases, client, count, facts, lays, place, replicate, shared, snapshot, stated, turn,
    with_leader, writes, Standby,
};

/// The standard `google.rpc.Status` envelope for gRPC error details.
#[derive(Clone, PartialEq, prost::Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<prost_types::Any>,
}

fn stored(lease: &Path) -> LeaseRecord {
    FileLease::new(lease)
        .read()
        .expect("the lease file reads")
        .expect("the lease file holds a record")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_standby_is_sent_the_log_from_its_place_and_restored_from_any_other() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    with_leader(shared(&dir), |leader| async move {
        let id = writes(&leader, 3);
        let base = snapshot(leader.replication).await.expect("a snapshot");
        let term = base.replication_term;
        assert_ne!(term, 0, "the leader's place stands under its term");
        // The run draws its starting sequence. Count back a take, registration and three changes.
        let start = base.replication_seq - 5;
        assert_ne!(start, 0, "a run draws where its places start");
        let nth = |write: u64| start + write;

        let mut fresh = replicate(leader.replication, place(0, 0))
            .await
            .expect("a stream");
        let first = fresh.batch().await;
        assert_eq!((first.first_seq, first.term), (nth(1), term));
        assert_eq!(
            cases(&first.events),
            [
                "term",
                "membership",
                "membership",
                "membership",
                "membership"
            ]
        );
        let Some(Sent::Membership(registered)) = &first.events[1].event else {
            panic!("the registration");
        };
        assert_eq!((registered.seq, registered.term), (nth(2), term));
        assert!(matches!(&registered.event, Some(Event::Registered(row)) if row.id == id.0));

        let mut joined = replicate(leader.replication, place(nth(5), term))
            .await
            .expect("a stream");
        turn(&leader, id, 3);
        let next = joined.batch().await;
        assert_eq!((next.first_seq, next.term), (nth(6), term));
        assert_eq!(cases(&next.events), ["membership"]);
        assert_eq!(fresh.batch().await.events, next.events);
        // An idle second: the leader says where its head stands.
        let beat = joined.beat().await;
        assert_eq!((beat.first_seq, beat.term), (nth(7), term));

        // Here the standby saw the current term, but its position is past the head
        // or lacks an applied term. Either requires resync.
        for lost in [place(nth(70), term), {
            let mut replica_hello = place(nth(5), term);
            replica_hello.last_applied_term = 0;
            replica_hello
        }] {
            let mut stream = replicate(leader.replication, lost.clone())
                .await
                .expect("a stream");
            let restored = stream.restored().await.expect("a snapshot");
            let at = (restored.replication_seq, restored.replication_term);
            assert_eq!(at, (nth(6), term), "{lost:?}");
            assert_eq!(restored.workers.len(), 1, "{lost:?}");
            assert!(restored.loads.is_empty(), "{lost:?}");
            let beat = stream.beat().await;
            assert_eq!((beat.first_seq, beat.term), (nth(7), term));
        }

        joined
            .frames
            .send({
                let mut replica_frame = proto::ReplicaFrame::default();
                replica_frame.frame = Some(Frame::Hello(place(nth(6), term)));
                replica_frame
            })
            .await
            .expect("the stream's own channel");
        assert_eq!(joined.ended().await, Some(Code::FailedPrecondition));

        let mut later = place(nth(5), term);
        later.term_seen = term + 1;
        let Err(deposed) = replicate(leader.replication, later).await else {
            panic!("a standby that saw a later term is not served");
        };
        assert_eq!(deposed.code(), Code::FailedPrecondition);
        // This replica knows no leader to name in the NotLeader detail.
        let details = RpcStatus::decode(deposed.details()).expect("a google.rpc.Status");
        assert_eq!(details.code, Code::FailedPrecondition as i32);
        let [detail] = details.details.as_slice() else {
            panic!("one detail: {details:?}");
        };
        assert_eq!(
            detail.type_url,
            "type.googleapis.com/smg.policy.v1.NotLeader"
        );
        let named = proto::NotLeader::decode(detail.value.as_slice()).expect("a NotLeader");
        assert_eq!(named.leader_address, "", "this replica knows no leader");

        // The higher term in the hello prompts the leader to step down. The open stream
        // must abort when it next finds the fence closed.
        assert_eq!(fresh.ended().await, Some(Code::Aborted));
        // The fence closes before the release is written. Expiry alone could also abort
        // the stream without changing the record. The release proves the step-down
        // but cannot establish which event ended the stream.
        let released = tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let record = stored(&lease);
                if record.is_released() {
                    break record;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the leave's release within 30 s");
        assert_eq!(released.term, term + 1);

        // During the hold in `settings`, the closed fence rejects even a previously
        // accepted hello before inspecting its fields.
        let Err(left) = replicate(leader.replication, place(nth(5), term)).await else {
            panic!("a replica that left its lease serves no standby");
        };
        assert_eq!(left.code(), Code::FailedPrecondition);
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_standby_that_acknowledges_nothing_is_cut_at_its_backlog() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        let id = writes(&leader, 0);
        let mut hello = place(0, 0);
        hello.max_backlog = 300;
        // Read each round before writing the next. Even an acknowledgement one round
        // late keeps this standby below its 300-event backlog.
        let mut steady = replicate(leader.replication, hello.clone())
            .await
            .expect("a stream");
        let base = snapshot(leader.replication).await.expect("a snapshot");
        let mut head = base.replication_seq;
        for _ in 0..8 {
            for count in 0..100 {
                turn(&leader, id, count);
            }
            head += 100;
            steady.until(head).await;
            steady
                .frames
                .send({
                    let mut replica_frame = proto::ReplicaFrame::default();
                    replica_frame.frame = Some(Frame::Ack({
                        let mut replication_ack = proto::ReplicationAck::default();
                        replication_ack.seq = head;
                        replication_ack
                    }));
                    replica_frame
                })
                .await
                .expect("the stream's own channel");
        }

        // A full backlog left unacknowledged for a second triggers resync on this stream.
        let mut slow = replicate(leader.replication, hello)
            .await
            .expect("a stream");
        let mut held = 0;
        let cut = loop {
            let batch = slow.batch().await;
            if batch.resync_required {
                break batch;
            }
            held += batch.events.len();
            assert!(held <= 300, "{held} events and no cut");
        };
        assert_eq!(held, 300, "events before the cut");
        assert!(cut.events.is_empty());
        let restored = slow.snapshot().await.expect("the snapshot");
        assert_eq!(restored.replication_seq, head);
        assert_eq!(slow.beat().await.first_seq, head + 1);

        // A backlog smaller than a normal batch limits the batch size too.
        let mut small = place(0, 0);
        small.max_backlog = 64;
        let mut patient = replicate(leader.replication, small)
            .await
            .expect("a stream");
        let mut at = 0;
        while at < head {
            let batch = patient.batch().await;
            assert!(!batch.resync_required, "cut at {at}");
            assert!(batch.events.len() <= 64, "{}", batch.events.len());
            at = batch.first_seq + count(batch.events.len()) - 1;
            patient
                .frames
                .send(ack(at))
                .await
                .expect("the stream's own channel");
        }
        assert_eq!(at, head);
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_standby_behind_wide_replacements_catches_up_in_messages_the_transport_reads() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        // A replacement carries both rows. With three maximum-size label values per row,
        // the usual event count per batch would exceed the client's 4 MiB limit.
        for incarnation in 1..=257 {
            let wide = WorkerFacts {
                labels: ["a", "b", "c"]
                    .map(|key| (key.to_owned(), "v".repeat(4_096)))
                    .into(),
                ..facts("http://a:8000", incarnation, 0)
            };
            lays(&leader, wide);
        }
        let mut standby = replicate(leader.replication, place(0, 0))
            .await
            .expect("a stream");
        let base = snapshot(leader.replication).await.expect("a snapshot");
        let events = standby.until(base.replication_seq).await;
        assert_eq!(events.len(), 258);
        let bytes: usize = events.iter().map(prost::Message::encoded_len).sum();
        assert!(bytes > 4 * 1024 * 1024, "{bytes}");
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_controller_that_leads_itself_serves_no_standby() {
    with_leader(LeasePlace::Process, |leader| async move {
        writes(&leader, 3);
        let Err(refused) = replicate(leader.replication, place(0, 0)).await else {
            panic!("no standby follows a lease in the leader's own process");
        };
        assert_eq!(refused.code(), Code::FailedPrecondition);
        let refused = snapshot(leader.replication)
            .await
            .expect_err("nor is one restored from it");
        assert_eq!(refused.code(), Code::FailedPrecondition);
    })
    .await;
}

/// The hello must match the transport principal and cannot supply a missing one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_standby_is_the_principal_its_call_states() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        writes(&leader, 1);
        let mut other = place(0, 0);
        other.replica_id = "replication-2".to_owned();
        let refused = replicate(leader.replication, other)
            .await
            .err()
            .expect("the hello names another replica");
        assert_eq!(refused.code(), Code::Unauthenticated);
        assert_eq!(
            refused.message(),
            "the hello's replica_id is not the principal the call is from"
        );
        let (_frames, sent) = mpsc::channel::<proto::ReplicaFrame>(1);
        let unnamed = client(leader.replication)
            .await
            .replicate(ReceiverStream::new(sent))
            .await
            .expect_err("the call states no name");
        assert_eq!(unnamed.code(), Code::Unauthenticated);
        let mut joined = replicate(leader.replication, place(0, 0))
            .await
            .expect("a stream");
        assert!(!joined.batch().await.events.is_empty());
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_frame_out_of_the_streams_order_is_refused_and_a_frame_of_no_kind_is_invalid() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        writes(&leader, 1);
        for (frame, code) in [
            (
                Some(Frame::Ack({
                    let mut replication_ack = proto::ReplicationAck::default();
                    replication_ack.seq = 1;
                    replication_ack
                })),
                Code::FailedPrecondition,
            ),
            (None, Code::InvalidArgument),
        ] {
            let (frames, sent) = mpsc::channel(1);
            frames
                .send({
                    let mut replica_frame = proto::ReplicaFrame::default();
                    replica_frame.frame = frame;
                    replica_frame
                })
                .await
                .expect("the stream's own channel");
            let refused = client(leader.replication)
                .await
                .replicate(stated(ReceiverStream::new(sent)))
                .await
                .expect_err("the first frame is the hello");
            assert_eq!(refused.code(), code);
        }
        let mut joined = replicate(leader.replication, place(0, 0))
            .await
            .expect("a stream");
        joined
            .frames
            .send({
                let mut replica_frame = proto::ReplicaFrame::default();
                replica_frame.frame = None;
                replica_frame
            })
            .await
            .expect("the stream's own channel");
        assert_eq!(joined.ended().await, Some(Code::InvalidArgument));
        // Unreadable frames must propagate the transport error. This one exceeds 4 MiB.
        let mut joined = replicate(leader.replication, place(0, 0))
            .await
            .expect("a stream");
        let mut wide = place(0, 0);
        wide.replica_id = "r".repeat(5 << 20);
        joined
            .frames
            .send({
                let mut replica_frame = proto::ReplicaFrame::default();
                replica_frame.frame = Some(Frame::Hello(wide));
                replica_frame
            })
            .await
            .expect("the stream's own channel");
        assert_eq!(joined.ended().await, Some(Code::OutOfRange));
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_standby_that_closes_its_half_ends_the_stream() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        writes(&leader, 1);
        let Standby {
            frames,
            mut batches,
            ..
        } = replicate(leader.replication, place(0, 0))
            .await
            .expect("a stream");
        drop(frames);
        // What was on its way arrives, then the stream ends with no status.
        let ended = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                match batches.message().await {
                    Ok(Some(_)) => {}
                    Ok(None) => break Ok(()),
                    Err(status) => break Err(status),
                }
            }
        })
        .await
        .expect("the stream ends within 20 s");
        assert!(ended.is_ok(), "{ended:?}");
    })
    .await;
}

/// A renewal can undo a removal between its read and rename. Repeat until the stream
/// ends so a removal can survive until the holder's next lease check.
async fn removed_again(lease: &Path) -> Infallible {
    loop {
        let _ = std::fs::remove_file(lease);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// On seeing the lease gone, abort the open stream and refuse even a hello requiring resync.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_that_loses_its_lease_ends_its_stream_and_joins_no_other() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    with_leader(shared(&dir), |leader| async move {
        writes(&leader, 3);
        let base = snapshot(leader.replication).await.expect("a snapshot");
        let held = place(base.replication_seq, base.replication_term);
        let mut open = replicate(leader.replication, held.clone())
            .await
            .expect("a stream");
        // Poll once to put this request ahead of `Leader` on the connection.
        // The reply establishes transport order but cannot show whether the runtime
        // has admitted the stream yet.
        let mut waits = client(leader.replication).await;
        let (late, sent) = mpsc::channel(1);
        let mut call = Box::pin({
            let mut waits = waits.clone();
            async move {
                waits
                    .replicate(stated(ReceiverStream::new(sent)))
                    .await
                    .map(|_| ())
            }
        });
        tokio::select! {
            biased;
            early = &mut call => panic!("the call waits for its hello, not {early:?}"),
            () = std::future::ready(()) => {}
        }
        let mut waiting = JoinSet::new();
        waiting.spawn(call);
        waits
            .leader(proto::LeaderRequest::default())
            .await
            .expect("the leader's word while it leads");
        std::fs::remove_file(&lease).expect("the lease file");
        let ended = tokio::select! {
            ended = open.ended() => ended,
            never = removed_again(&lease) => match never {},
        };
        assert_eq!(ended, Some(Code::Aborted));
        let lost = place(base.replication_seq + 1_000, base.replication_term);
        late.send({
            let mut replica_frame = proto::ReplicaFrame::default();
            replica_frame.frame = Some(Frame::Hello(lost));
            replica_frame
        })
        .await
        .expect("the call's own channel");
        let refused = tokio::time::timeout(Duration::from_secs(20), waiting.join_next())
            .await
            .expect("the leader answers within 20 s")
            .expect("the one call")
            .expect("the call's task")
            .expect_err("a replica that lost the lead joins no feed");
        // If admitted before the loss, this call aborts on rechecking the fence at hello.
        // If first checked after the loss, it fails the precondition at admission.
        assert!(
            matches!(refused.code(), Code::Aborted | Code::FailedPrecondition),
            "{refused:?}"
        );
        for after in [
            replicate(leader.replication, held).await.map(|_| ()),
            snapshot(leader.replication).await.map(|_| ()),
        ] {
            let refused = after.expect_err("no call is served past the lead");
            assert_eq!(refused.code(), Code::FailedPrecondition);
        }
    })
    .await;
}

fn ack(seq: u64) -> proto::ReplicaFrame {
    let mut replica_frame = proto::ReplicaFrame::default();
    replica_frame.frame = Some(Frame::Ack({
        let mut replication_ack = proto::ReplicationAck::default();
        replication_ack.seq = seq;
        replication_ack
    }));
    replica_frame
}
