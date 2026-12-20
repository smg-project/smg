//! Standbys restore from snapshot parts on their stream and replay the log from each snapshot's
//! position, which must reproduce the next snapshot without gaps. The operators' `GetSnapshot`
//! restores no standby.

use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::Duration,
};

use smg_grand_central::service::proto;
use tonic::{Code, Status};

use crate::{
    cases, churn, client, count, facts, lays, place, replicate, shared, snapshot, stated, turn,
    with_leader, writes, written_past, Twin,
};

async fn get_snapshot(addr: SocketAddr) -> Result<proto::Snapshot, Status> {
    client(addr)
        .await
        .get_snapshot(stated(proto::SnapshotRequest::default()))
        .await
        .map(tonic::Response::into_inner)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_and_the_batches_after_it_are_the_next_snapshot_under_a_writer() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        let stop = Arc::new(AtomicBool::new(false));
        let writer = {
            let hands = (Arc::clone(&leader.workers), Arc::clone(&leader.store));
            let stop = Arc::clone(&stop);
            thread::spawn(move || churn(&hands, &stop))
        };
        let mut streams = Vec::new();
        for _ in 0..3 {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let mut standby = replicate(leader.replication, place(1, 0))
                .await
                .expect("a stream");
            let taken = standby.restored().await.expect("a snapshot");
            // Require a write between snapshots even if the writer was delayed.
            written_past(&leader, taken.replication_seq).await;
            streams.push((standby, taken));
        }
        let first = streams[0].1.replication_seq;
        written_past(&leader, first + 100).await;
        stop.store(true, Ordering::Relaxed);
        let rounds = writer.join().expect("the writer");
        let last = snapshot(leader.replication).await.expect("a snapshot");
        let later = streams.iter().skip(1).map(|(_, taken)| taken.clone());
        let nexts: Vec<_> = later.chain([last]).collect();

        let mut events = 0;
        for ((mut standby, from), to) in streams.into_iter().zip(nexts) {
            assert!(
                from.replication_seq < to.replication_seq,
                "the writer wrote"
            );
            let mut twin = Twin::of(&from);
            let told = standby.until(to.replication_seq).await;
            let positions = to.replication_seq - from.replication_seq;
            assert_eq!(count(told.len()), positions, "no gap after a snapshot");
            for event in &told {
                twin.apply(event).expect("an event the leader journals");
                events += 1;
            }
            let apart = twin.apart(&Twin::of(&to));
            assert!(
                apart.is_empty(),
                "the snapshot at {} and the events after it are not the snapshot at {}: {apart:?}",
                from.replication_seq,
                to.replication_seq
            );
        }
        assert!(events >= 100, "{events} events of {rounds} rounds");
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_snapshot_call_restores_no_standby() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        let id = writes(&leader, 2);
        let restored = snapshot(leader.replication).await.expect("a snapshot");
        let rows: Vec<u64> = restored.workers.iter().map(|row| row.id).collect();
        assert_eq!(rows, [id.0]);
        assert!(restored.loads.is_empty());
        // Here only control serves this operator call. Omitting slices requests all of them.
        // Without a spec source, control refuses the spec slice by name.
        for (addr, code) in [
            (leader.replication, Code::PermissionDenied),
            (leader.gateway, Code::PermissionDenied),
            (leader.control, Code::Unimplemented),
        ] {
            let refused = get_snapshot(addr).await.expect_err("no snapshot");
            assert_eq!(refused.code(), code, "{addr}");
        }
        let slice = |slice: proto::snapshot_request::Slice| {
            stated({
                let mut snapshot_request = proto::SnapshotRequest::default();
                snapshot_request.slices = vec![slice.into()];
                snapshot_request
            })
        };
        let mut operator = client(leader.control).await;
        let read = operator
            .get_snapshot(slice(proto::snapshot_request::Slice::Workers))
            .await
            .expect("the rows")
            .into_inner();
        let rows: Vec<u64> = read.workers.iter().map(|row| row.id).collect();
        assert_eq!(rows, [id.0]);
        assert!(read.term > 0, "{read:?}");
        assert_eq!(read.controller_id, "replication-0");
        assert!(read.loads.is_empty() && read.spec.is_none() && !read.truncated);
        assert_eq!(
            (
                read.replication_seq,
                read.replication_term,
                read.membership_epoch
            ),
            (0, 0, 0)
        );
        let refused = operator
            .get_snapshot(slice(proto::snapshot_request::Slice::Spec))
            .await
            .expect_err("no spec source");
        assert_eq!(
            (refused.code(), refused.message()),
            (
                Code::Unimplemented,
                "slices: SLICE_SPEC is not served by a controller started with no spec source"
            )
        );
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_store_past_one_message_restores_a_standby_whole_on_its_stream() {
    let dir = tempfile::tempdir().expect("a temp dir");
    with_leader(shared(&dir), |leader| async move {
        let wide = "k".repeat(2_000);
        for row in 0..1_500 {
            lays(&leader, facts(&format!("http://{wide}-{row}:8000"), 1, 0));
        }
        let id = writes(&leader, 3);
        let mut standby = replicate(leader.replication, place(1, 0))
            .await
            .expect("a stream");
        let restored = standby.restored().await.expect("a snapshot");
        let (parts, bytes) = (standby.parts.len(), standby.parts.iter().sum::<usize>());
        assert!(bytes > 4 * 1024 * 1024, "{bytes} bytes in {parts} parts");
        // Allow half the transport's 4 MiB limit for rows plus 64 bytes for batch fields.
        let page = 2 * 1024 * 1024 + 64;
        assert!(standby.parts.iter().all(|part| *part <= page));
        let held = leader.workers.checkpoint(&leader.store);
        assert_eq!(held.rows.len(), 1_501, "every row the case laid");
        let at = (restored.replication_seq, restored.replication_term);
        assert_eq!(at, (held.at.seq, held.at.term));
        assert_eq!(restored.membership_epoch, held.epoch);
        let told: Vec<u64> = restored.workers.iter().map(|row| row.id).collect();
        let rows: Vec<u64> = held.rows.iter().map(|row| row.id.0).collect();
        assert_eq!(told, rows);
        // The order is held here: the snapshot was sent from such a cut.
        let keys: Vec<&str> = held.rows.iter().map(|row| &*row.facts.key).collect();
        assert!(keys.windows(2).all(|pair| pair[0] < pair[1]), "by key");
        assert!(restored.loads.is_empty());
        turn(&leader, id, 3);
        let next = standby.batch().await;
        assert_eq!((next.first_seq, next.term), (at.0 + 1, at.1));
        assert_eq!(cases(&next.events), ["membership"]);
    })
    .await;
}
