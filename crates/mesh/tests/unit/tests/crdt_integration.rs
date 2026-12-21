use std::sync::Arc;

use bytes::Bytes;
use prost::Message;
use tokio::sync::mpsc::error::TryRecvError;

use crate::{
    crdt_kv::{
        decode as decode_epoch_count, encode as encode_epoch_count, CrdtOrMap, CrdtWatermark,
        EpochCount, Operation, OperationLog,
    },
    kv::MeshKV,
    service::gossip::{CrdtAck, CrdtBatch, CrdtKeyVersion},
    transport::{
        crdt_batch::{
            build_crdt_batches, build_tagged_crdt_batches, crdt_ack_to_watermark,
            dispatch_crdt_batch, wrap_crdt_batch,
        },
        limits::{MAX_MESSAGE_SIZE, MAX_STREAM_CHUNK_BYTES},
    },
    MergeStrategy,
};

fn build_log_batches(
    log: &OperationLog,
    acked: &CrdtWatermark,
    max_bytes: usize,
) -> Vec<CrdtBatch> {
    build_tagged_crdt_batches(
        log.operations()
            .iter()
            .enumerate()
            .filter_map(|(i, op)| acked.allows(op).then_some((op, log.is_epoch_max_wins(i)))),
        max_bytes,
    )
}

fn deliver_crdt(sender: &MeshKV, receiver: &MeshKV) {
    let ops = sender.collect_round_batch().crdt_ops;
    for batch in build_log_batches(&ops, &CrdtWatermark::new(), MAX_STREAM_CHUNK_BYTES) {
        dispatch_crdt_batch(receiver, batch);
    }
}

fn pending_ops(sender: &MeshKV, acked: &CrdtWatermark) -> Vec<Operation> {
    sender
        .collect_round_batch()
        .crdt_ops
        .operations()
        .iter()
        .filter(|op| acked.allows(op))
        .cloned()
        .collect()
}

fn deliver_crdt_watermarked(sender: &MeshKV, receiver: &MeshKV, acked: &mut CrdtWatermark) {
    let ops = sender.collect_round_batch().crdt_ops;
    for batch in build_log_batches(&ops, acked, MAX_STREAM_CHUNK_BYTES) {
        let ack = dispatch_crdt_batch(receiver, batch);
        acked.merge_max(&ack);
    }
}

fn flatten(fragments: &[Bytes]) -> Vec<u8> {
    fragments.iter().flat_map(|b| b.iter().copied()).collect()
}

#[test]
fn remote_crdt_batch_converges_store() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"v1".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    assert_eq!(r_ns.get("worker:a"), None);

    deliver_crdt(&sender, &receiver);
    assert_eq!(
        r_ns.get("worker:a"),
        Some(b"v1".to_vec()),
        "CRDT op-log delivered over the wire converges the receiver's store"
    );
}

#[tokio::test]
async fn remote_merge_fires_subscriber_with_value() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"v1".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    let mut sub = r_ns.subscribe("");

    deliver_crdt(&sender, &receiver);

    let (key, payload) = sub
        .receiver
        .recv()
        .await
        .expect("remote merge fires a subscriber event");
    assert_eq!(key, "worker:a");
    assert_eq!(flatten(&payload.expect("insert delivers a value")), b"v1");
}

#[tokio::test]
async fn redelivering_same_batch_fires_no_new_event() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"v1".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    let mut sub = r_ns.subscribe("");

    deliver_crdt(&sender, &receiver);
    let _ = sub.receiver.recv().await.expect("first delivery fires");

    deliver_crdt(&sender, &receiver);
    assert!(
        matches!(sub.receiver.try_recv(), Err(TryRecvError::Empty)),
        "idempotent re-delivery must not fire a subscriber event"
    );
}

#[tokio::test]
async fn rl_remote_merge_subscriber_sees_canonical_shard() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    s_ns.put("rl:global:node-a", encode_epoch_count(7, 42).to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let mut sub = r_ns.subscribe("");

    deliver_crdt(&sender, &receiver);

    let (key, payload) = sub
        .receiver
        .recv()
        .await
        .expect("rl remote merge fires a subscriber event");
    assert_eq!(key, "rl:global:node-a");
    let bytes = flatten(&payload.expect("insert delivers a value"));
    assert_ne!(
        bytes.len(),
        encode_epoch_count(7, 42).len(),
        "subscriber sees the encoded shard, not the raw 16-byte payload"
    );
    assert_eq!(
        decode_epoch_count(&bytes),
        Some(EpochCount {
            epoch: 7,
            count: 42
        })
    );
    assert_eq!(
        r_ns.get("rl:global:node-a"),
        Some(bytes),
        "remote-merge notification shape matches get()"
    );
}

#[tokio::test]
async fn remote_tombstone_after_insert_notifies_none() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"v1".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    let mut sub = r_ns.subscribe("");

    deliver_crdt(&sender, &receiver);
    let (_, payload) = sub.receiver.recv().await.expect("insert fires");
    assert!(payload.is_some());

    s_ns.delete("worker:a");
    deliver_crdt(&sender, &receiver);

    let (key, payload) = sub.receiver.recv().await.expect("tombstone fires");
    assert_eq!(key, "worker:a");
    assert!(payload.is_none(), "tombstone notifies None");
    assert_eq!(r_ns.get("worker:a"), None);
}

#[test]
fn round_batch_snapshot_is_shared_until_write() {
    let mesh = MeshKV::new("node-a".to_string());
    let ns = mesh.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    ns.put("worker:a", b"v1".to_vec());

    let first = mesh.collect_round_batch().crdt_ops;
    let second = mesh.collect_round_batch().crdt_ops;
    assert!(
        Arc::ptr_eq(&first, &second),
        "no writes between rounds: the snapshot Arc is reused"
    );

    ns.put("worker:b", b"v2".to_vec());
    let third = mesh.collect_round_batch().crdt_ops;
    assert!(
        !Arc::ptr_eq(&second, &third),
        "a write invalidates the cached snapshot"
    );
    assert!(third.operations().iter().any(|op| op.key() == "worker:b"));
}

#[test]
fn relayed_rl_merge_invalidates_round_batch_snapshot() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

    let relay = MeshKV::new("relay".to_string());
    relay.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

    let before = relay.collect_round_batch().crdt_ops;
    s_ns.put("rl:global:node-a", encode_epoch_count(1, 5).to_vec());
    deliver_crdt(&sender, &relay);

    let after = relay.collect_round_batch().crdt_ops;
    assert!(
        !Arc::ptr_eq(&before, &after),
        "a remote rl merge invalidates the cached snapshot"
    );
    assert!(
        after
            .operations()
            .iter()
            .any(|op| op.key() == "rl:global:node-a"),
        "the relay's outgoing batch carries the merged rl op"
    );
}

#[test]
fn op_log_stays_bounded_by_live_keys() {
    let mesh = MeshKV::new("node-a".to_string());
    let ns = mesh.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    for i in 0..500u32 {
        ns.put("worker:hot", i.to_be_bytes().to_vec());
    }
    let ops = mesh.collect_round_batch().crdt_ops;
    assert!(
        ops.operations().len() <= 65,
        "log must stay bounded by live keys, got {}",
        ops.operations().len()
    );
    assert_eq!(
        ns.get("worker:hot"),
        Some(499u32.to_be_bytes().to_vec()),
        "compaction keeps the latest value"
    );
}

#[test]
fn gc_tombstones_respects_grace_through_mesh_kv() {
    let mesh = MeshKV::new("node-a".into());
    let ns = mesh.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    ns.put("worker:a", b"v".to_vec());
    ns.delete("worker:a");
    assert_eq!(
        mesh.gc_tombstones(),
        0,
        "a fresh tombstone survives the grace period"
    );
}

#[test]
fn caught_up_peer_is_sent_nothing() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"v1".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    let mut acked = CrdtWatermark::new();
    deliver_crdt_watermarked(&sender, &receiver, &mut acked);

    assert!(
        pending_ops(&sender, &acked).is_empty(),
        "once acked, a caught-up peer is sent nothing"
    );
}

#[test]
fn ack_advances_watermark_to_delivered_version() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"v1".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    let sent_op_id = pending_ops(&sender, &CrdtWatermark::new())
        .iter()
        .find(|op| op.key() == "worker:a")
        .map(|op| (op.timestamp(), op.replica_id()))
        .expect("worker:a is pending before any ack");

    let mut acked = CrdtWatermark::new();
    assert_eq!(acked.get("worker:a"), None);
    deliver_crdt_watermarked(&sender, &receiver, &mut acked);
    assert_eq!(
        acked.get("worker:a"),
        Some(sent_op_id),
        "ack advances the watermark to the delivered op-id"
    );
}

#[test]
fn lost_ack_resends_key_until_acked() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"v1".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    let mut acked = CrdtWatermark::new();
    for batch in build_crdt_batches(&pending_ops(&sender, &acked), MAX_STREAM_CHUNK_BYTES) {
        let _lost_ack = dispatch_crdt_batch(&receiver, batch);
    }
    assert_eq!(
        r_ns.get("worker:a"),
        Some(b"v1".to_vec()),
        "the batch merged even though its ack was lost"
    );

    assert!(
        !pending_ops(&sender, &acked).is_empty(),
        "a lost ack leaves the key pending, so it is resent"
    );

    deliver_crdt_watermarked(&sender, &receiver, &mut acked);
    assert!(
        pending_ops(&sender, &acked).is_empty(),
        "the key stops resending once acked"
    );
}

#[test]
fn dropping_one_keys_batch_does_not_strand_it() {
    // A per-replica watermark could advance past a lower-versioned op of the same author on a
    // different key and strand it. Per-key tracking resends only the dropped key.
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", vec![0u8; 200]);
    s_ns.put("worker:b", vec![1u8; 200]);

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    let mut acked = CrdtWatermark::new();
    // A budget that fits one ~200-byte op per frame forces two separate batches.
    let batches = build_crdt_batches(&pending_ops(&sender, &acked), 300);
    assert!(
        batches.len() >= 2,
        "two large keys must split into separate batches"
    );

    let ack = dispatch_crdt_batch(&receiver, batches[0].clone());
    acked.merge_max(&ack);
    let delivered = [r_ns.get("worker:a"), r_ns.get("worker:b")]
        .iter()
        .filter(|v| v.is_some())
        .count();
    assert_eq!(
        delivered, 1,
        "exactly one key delivered; the other was dropped"
    );

    deliver_crdt_watermarked(&sender, &receiver, &mut acked);
    assert_eq!(r_ns.get("worker:a"), Some(vec![0u8; 200]));
    assert_eq!(r_ns.get("worker:b"), Some(vec![1u8; 200]));
}

#[test]
fn filter_is_per_key_selective() {
    let sender = MeshKV::new("sender".to_string());
    let s_ns = sender.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    s_ns.put("worker:a", b"a".to_vec());

    let receiver = MeshKV::new("receiver".to_string());
    let r_ns = receiver.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    let mut acked = CrdtWatermark::new();
    deliver_crdt_watermarked(&sender, &receiver, &mut acked);

    s_ns.put("worker:b", b"b".to_vec());
    let pending = pending_ops(&sender, &acked);
    assert_eq!(pending.len(), 1, "only the unacked key is sent");
    assert_eq!(pending[0].key(), "worker:b");

    deliver_crdt_watermarked(&sender, &receiver, &mut acked);
    assert_eq!(r_ns.get("worker:a"), Some(b"a".to_vec()));
    assert_eq!(r_ns.get("worker:b"), Some(b"b".to_vec()));
}

#[test]
fn epoch_max_wins_relay_forwards_lower_lamport_higher_epoch_after_ack() {
    let key = "tree:clear:w:http://w1";
    let node_a = MeshKV::new("node-a".to_string());
    let node_b = MeshKV::new("node-b".to_string());
    let node_c = MeshKV::new("node-c".to_string());
    let a_ns = node_a.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let b_ns = node_b.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let c_ns = node_c.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);

    for i in 0..20 {
        a_ns.put(
            &format!("tree:clear:warmup:{i}"),
            encode_epoch_count(1, 0).to_vec(),
        );
    }
    a_ns.put(key, encode_epoch_count(100, 0).to_vec());

    let mut acked_a_to_c = CrdtWatermark::new();
    deliver_crdt_watermarked(&node_a, &node_c, &mut acked_a_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("initial clear delivered")),
        Some(EpochCount {
            epoch: 100,
            count: 0,
        })
    );

    b_ns.put(key, encode_epoch_count(200, 0).to_vec());
    deliver_crdt(&node_b, &node_a);
    assert_eq!(
        decode_epoch_count(&a_ns.get(key).expect("relay merges higher epoch")),
        Some(EpochCount {
            epoch: 200,
            count: 0,
        })
    );

    deliver_crdt_watermarked(&node_a, &node_c, &mut acked_a_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("peer C receives relayed epoch")),
        Some(EpochCount {
            epoch: 200,
            count: 0,
        }),
        "relay must advance version so peer C sees higher epoch from lower-Lamport writer"
    );

    let mut acked_c_to_b = CrdtWatermark::new();
    deliver_crdt_watermarked(&node_c, &node_b, &mut acked_c_to_b);
    let mut acked_b_to_c = CrdtWatermark::new();
    deliver_crdt_watermarked(&node_b, &node_c, &mut acked_b_to_c);
    assert!(
        pending_ops(&node_c, &acked_c_to_b).is_empty(),
        "converged peer must not cascade-bump on redelivery"
    );
    assert!(
        pending_ops(&node_a, &acked_a_to_c).is_empty(),
        "relay watermark must settle after forwarding bumped winner"
    );
}

#[test]
fn epoch_max_wins_relay_forwards_restarted_same_name_writer_after_ack() {
    let key = "tree:clear:w:http://w2";
    let writer_v1 = MeshKV::new("gateway-a".to_string());
    let relay = MeshKV::new("gateway-relay".to_string());
    let peer_c = MeshKV::new("gateway-c".to_string());
    let w1_ns = writer_v1.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let r_ns = relay.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let c_ns = peer_c.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);

    for i in 0..20 {
        w1_ns.put(
            &format!("tree:clear:warmup:{i}"),
            encode_epoch_count(1, 0).to_vec(),
        );
    }
    w1_ns.put(key, encode_epoch_count(100, 0).to_vec());
    deliver_crdt(&writer_v1, &relay);

    let mut acked_r_to_c = CrdtWatermark::new();
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("initial clear reaches peer C")),
        Some(EpochCount {
            epoch: 100,
            count: 0,
        })
    );

    let writer_v2 = MeshKV::new("gateway-a".to_string());
    let w2_ns = writer_v2.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    w2_ns.put(key, encode_epoch_count(200, 0).to_vec());
    deliver_crdt(&writer_v2, &relay);
    assert_eq!(
        decode_epoch_count(&r_ns.get(key).expect("relay merges restarted writer")),
        Some(EpochCount {
            epoch: 200,
            count: 0,
        })
    );

    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("peer C receives restarted writer")),
        Some(EpochCount {
            epoch: 200,
            count: 0,
        }),
        "relay must forward higher epoch after same-name writer restarts at Lamport 1"
    );
}

#[test]
fn epoch_max_wins_relay_does_not_bump_on_lower_epoch_or_pre_tombstone_insert() {
    let key = "tree:clear:w:http://w3";
    let node_a = MeshKV::new("node-a".to_string());
    let node_b = MeshKV::new("node-b".to_string());
    let observer = MeshKV::new("node-observer".to_string());
    let a_ns = node_a.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let b_ns = node_b.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let _o_ns = observer.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);

    for i in 0..10 {
        a_ns.put(
            &format!("tree:clear:warmup:{i}"),
            encode_epoch_count(1, 0).to_vec(),
        );
    }
    a_ns.put(key, encode_epoch_count(100, 0).to_vec());

    let mut acked = CrdtWatermark::new();
    deliver_crdt_watermarked(&node_a, &observer, &mut acked);

    b_ns.put(key, encode_epoch_count(50, 0).to_vec());
    deliver_crdt(&node_b, &node_a);
    assert!(
        pending_ops(&node_a, &acked).is_empty(),
        "lower-epoch remote op must not trigger a relay version bump"
    );

    a_ns.delete(key);
    assert_eq!(a_ns.get(key), None);
    deliver_crdt_watermarked(&node_a, &observer, &mut acked);

    let late_writer = MeshKV::new("node-late".to_string());
    let late_ns = late_writer.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    late_ns.put(key, encode_epoch_count(999, 0).to_vec());
    deliver_crdt(&late_writer, &node_a);

    assert_eq!(
        a_ns.get(key),
        None,
        "pre-tombstone lower-Lamport insert must stay suppressed"
    );
    assert!(
        pending_ops(&node_a, &acked).is_empty(),
        "suppressed pre-tombstone insert must not bump tombstone version"
    );
}

#[test]
fn epoch_max_wins_relay_forwards_same_epoch_higher_count_and_keeps_tombstone_boundary() {
    let key = "rl:global:shared";
    let node_a = MeshKV::new("node-a".to_string());
    let node_b = MeshKV::new("node-b".to_string());
    let node_c = MeshKV::new("node-c".to_string());
    let a_ns = node_a.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let b_ns = node_b.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let c_ns = node_c.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

    let stale = MeshKV::new("node-stale".to_string());
    let stale_ns = stale.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    stale_ns.put(key, encode_epoch_count(999, 0).to_vec());

    for i in 0..5 {
        a_ns.put(&format!("rl:warmup:{i}"), encode_epoch_count(1, 0).to_vec());
    }
    a_ns.delete(key);
    for i in 5..20 {
        a_ns.put(&format!("rl:warmup:{i}"), encode_epoch_count(1, 0).to_vec());
    }
    a_ns.put(key, encode_epoch_count(100, 1).to_vec());

    let mut acked_a_to_c = CrdtWatermark::new();
    deliver_crdt_watermarked(&node_a, &node_c, &mut acked_a_to_c);

    for i in 0..10 {
        b_ns.put(&format!("rl:b:{i}"), encode_epoch_count(1, 0).to_vec());
    }
    b_ns.put(key, encode_epoch_count(100, 7).to_vec());
    deliver_crdt(&node_b, &node_a);

    deliver_crdt_watermarked(&node_a, &node_c, &mut acked_a_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("higher count relayed to C")),
        Some(EpochCount {
            epoch: 100,
            count: 7,
        })
    );

    deliver_crdt(&stale, &node_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("key stays live after stale insert")),
        Some(EpochCount {
            epoch: 100,
            count: 7,
        }),
        "tombstone boundary must survive relay version bump and reject pre-tombstone insert"
    );
}

#[test]
fn epoch_max_wins_relay_preserves_live_point_timestamps_and_relays_mid_version_tombstone() {
    let key = "rl:global:mid-tombstone";
    let relay = MeshKV::new("node-relay".to_string());
    let peer_c = MeshKV::new("node-c".to_string());
    let r_ns = relay.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let c_ns = peer_c.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

    let op_post = Operation::insert(
        key.to_string(),
        encode_epoch_count(5, 100).to_vec(),
        100,
        crate::crdt_kv::ReplicaId::new(),
    );
    let op_pre = Operation::insert(
        key.to_string(),
        encode_epoch_count(6, 0).to_vec(),
        90,
        crate::crdt_kv::ReplicaId::new(),
    );
    let op_mid_tombstone = Operation::remove(key.to_string(), 95, crate::crdt_kv::ReplicaId::new());

    for op in [op_post, op_pre] {
        for batch in build_crdt_batches(&[op], MAX_STREAM_CHUNK_BYTES) {
            dispatch_crdt_batch(&relay, batch);
        }
    }
    let mut acked_r_to_c = CrdtWatermark::new();
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("peer C sees epoch 6 before tombstone")),
        Some(EpochCount { epoch: 6, count: 0 })
    );

    for batch in build_crdt_batches(&[op_mid_tombstone], MAX_STREAM_CHUNK_BYTES) {
        dispatch_crdt_batch(&relay, batch);
    }
    assert_eq!(
        decode_epoch_count(&r_ns.get(key).expect("relay filters ts=90 and keeps ts=100")),
        Some(EpochCount {
            epoch: 5,
            count: 100,
        })
    );

    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("peer C receives rolled-back survivor")),
        Some(EpochCount {
            epoch: 5,
            count: 100,
        }),
        "mid-version tombstone must filter original ts=90 point and relay survivor to peer C"
    );
}

#[test]
fn epoch_max_wins_relay_forwards_delete_and_later_insert_under_bumped_watermark() {
    let key = "tree:clear:w:http://w-del";
    let relay = MeshKV::new("node-relay".to_string());
    let peer_c = MeshKV::new("node-c".to_string());
    let r_ns = relay.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let c_ns = peer_c.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);

    let push_op = |target: &MeshKV, op: Operation| {
        for batch in build_crdt_batches(&[op], MAX_STREAM_CHUNK_BYTES) {
            dispatch_crdt_batch(target, batch);
        }
    };

    push_op(
        &relay,
        Operation::insert(
            "tree:clear:clock".to_string(),
            encode_epoch_count(1, 0).to_vec(),
            1000,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(100, 0).to_vec(),
            20,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    let mut acked_r_to_c = CrdtWatermark::new();
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("initial clear reaches peer C")),
        Some(EpochCount {
            epoch: 100,
            count: 0,
        })
    );

    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(200, 0).to_vec(),
            1,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("bumped clear reaches peer C")),
        Some(EpochCount {
            epoch: 200,
            count: 0,
        })
    );

    push_op(
        &relay,
        Operation::remove(key.to_string(), 500, crate::crdt_kv::ReplicaId::new()),
    );
    assert_eq!(r_ns.get(key), None);
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        c_ns.get(key),
        None,
        "remote remove under bumped wire version must reach peer C"
    );

    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(999, 0).to_vec(),
            400,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    assert_eq!(
        r_ns.get(key),
        None,
        "pre-tombstone insert below logical boundary 500 must stay suppressed"
    );

    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(300, 0).to_vec(),
            600,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("post-tombstone insert reaches peer C")),
        Some(EpochCount {
            epoch: 300,
            count: 0,
        }),
        "lagging-clock insert above logical tombstone 500 must reach peer C"
    );
    assert!(
        pending_ops(&relay, &acked_r_to_c).is_empty(),
        "relay watermark must settle after forwarding delete and re-insert"
    );
}

#[test]
fn epoch_max_wins_relay_forwards_frontier_change_with_equal_epoch_count() {
    let key = "rl:global:frontier-eq";
    let relay = MeshKV::new("node-relay".to_string());
    let peer_c = MeshKV::new("node-c".to_string());
    let _r_ns = relay.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let c_ns = peer_c.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

    let push_op = |target: &MeshKV, op: Operation| {
        for batch in build_crdt_batches(&[op], MAX_STREAM_CHUNK_BYTES) {
            dispatch_crdt_batch(target, batch);
        }
    };

    push_op(
        &relay,
        Operation::insert(
            "rl:clock".to_string(),
            encode_epoch_count(1, 0).to_vec(),
            102,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(5, 100).to_vec(),
            100,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(6, 0).to_vec(),
            90,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );

    push_op(
        &peer_c,
        Operation::remove(key.to_string(), 101, crate::crdt_kv::ReplicaId::new()),
    );
    let mut acked_r_to_c = CrdtWatermark::new();
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        c_ns.get(key),
        None,
        "peer C keeps Tombstone(101) while acking relay snapshot above 102"
    );

    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(6, 0).to_vec(),
            102,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    deliver_crdt_watermarked(&relay, &peer_c, &mut acked_r_to_c);
    assert_eq!(
        decode_epoch_count(&c_ns.get(key).expect("peer C receives ts=102 survivor")),
        Some(EpochCount { epoch: 6, count: 0 }),
        "frontier change with equal EpochCount must bump wire version past peer C watermark"
    );
}

#[test]
fn epoch_max_wins_concurrent_merges_never_hide_winner_behind_acked_version() {
    for round in 0..20 {
        let key = format!("rl:race:{round}");
        let relay = MeshKV::new("node-relay".to_string());
        let peer_c = MeshKV::new("node-c".to_string());
        let r_ns = relay.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
        let c_ns = peer_c.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

        let mut ops_a = Vec::with_capacity(513);
        ops_a.push(Operation::insert(
            key.clone(),
            encode_epoch_count(7, 0).to_vec(),
            10,
            crate::crdt_kv::ReplicaId::new(),
        ));
        for j in 0..512 {
            ops_a.push(Operation::insert(
                format!("rl:pad:{round}:{j}"),
                encode_epoch_count(1, 0).to_vec(),
                100 + j,
                crate::crdt_kv::ReplicaId::new(),
            ));
        }
        let batches_a = build_crdt_batches(&ops_a, MAX_STREAM_CHUNK_BYTES);
        let batches_b = build_crdt_batches(
            &[Operation::insert(
                key.clone(),
                encode_epoch_count(6, 0).to_vec(),
                20,
                crate::crdt_kv::ReplicaId::new(),
            )],
            MAX_STREAM_CHUNK_BYTES,
        );

        let mut acked = CrdtWatermark::new();
        std::thread::scope(|scope| {
            let a_handle = scope.spawn(|| {
                for batch in batches_a {
                    dispatch_crdt_batch(&relay, batch);
                }
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while r_ns.get(&key).is_none() {
                if a_handle.is_finished() {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "round {round}: timed out waiting for thread A to insert {key}"
                );
                std::hint::spin_loop();
            }
            if r_ns.get(&key).is_none() {
                a_handle.join().expect("thread A must not panic");
                panic!("round {round}: thread A finished without inserting {key}");
            }
            for batch in batches_b {
                dispatch_crdt_batch(&relay, batch);
            }
            deliver_crdt_watermarked(&relay, &peer_c, &mut acked);
            a_handle.join().expect("thread A must not panic");
        });

        deliver_crdt_watermarked(&relay, &peer_c, &mut acked);
        assert_eq!(
            decode_epoch_count(&c_ns.get(&key).expect("peer C receives key")),
            Some(EpochCount { epoch: 7, count: 0 }),
            "round {round}: concurrent merge must not hide epoch 7 behind acked version 20"
        );
    }
}

#[test]
fn epoch_max_wins_relayed_tombstone_batch_pairs_logical_remove_for_older_peers() {
    let key = "rl:global:mixed-upgrade-delete";
    let relay = MeshKV::new("node-relay".to_string());
    let old_peer = MeshKV::new("node-old".to_string());
    let _r_ns = relay.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let old_ns = old_peer.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

    let push_op = |target: &MeshKV, op: Operation| {
        for batch in build_crdt_batches(&[op], MAX_STREAM_CHUNK_BYTES) {
            dispatch_crdt_batch(target, batch);
        }
    };

    push_op(
        &relay,
        Operation::insert(
            "rl:global:clock".to_string(),
            encode_epoch_count(1, 0).to_vec(),
            1000,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(100, 0).to_vec(),
            20,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    let mut acked = CrdtWatermark::new();
    deliver_crdt_watermarked(&relay, &old_peer, &mut acked);

    push_op(
        &relay,
        Operation::insert(
            key.to_string(),
            encode_epoch_count(200, 0).to_vec(),
            1,
            crate::crdt_kv::ReplicaId::new(),
        ),
    );
    deliver_crdt_watermarked(&relay, &old_peer, &mut acked);
    assert_eq!(
        decode_epoch_count(&old_ns.get(key).expect("old peer holds epoch 200")),
        Some(EpochCount {
            epoch: 200,
            count: 0,
        })
    );

    let tomb_replica = crate::crdt_kv::ReplicaId::new();
    push_op(
        &relay,
        Operation::remove(key.to_string(), 500, tomb_replica),
    );

    let log = relay.collect_round_batch().crdt_ops;
    // Prefix costs 233 B, Remove 90 B, marker 130 B: 380 B fits prefix plus one op (323/363 B)
    // but not both (453 B), so only pair-aware batching leaves the prefix alone in batch 0.
    let pad = Operation::insert(
        "rl:global:pad".to_string(),
        vec![0u8; 160],
        10,
        crate::crdt_kv::ReplicaId::new(),
    );
    let tagged_with_prefix = std::iter::once((&pad, false)).chain(
        log.operations()
            .iter()
            .enumerate()
            .filter_map(|(i, op)| acked.allows(op).then_some((op, log.is_epoch_max_wins(i)))),
    );
    let batches = build_tagged_crdt_batches(tagged_with_prefix, 380);
    assert_eq!(
        batches.len(),
        2,
        "prefix and tombstone pair must span two batches"
    );
    assert_eq!(
        batches[0].ops.len(),
        1,
        "prefix must stand alone when the tombstone pair cannot fit alongside it"
    );
    assert_eq!(batches[0].ops[0].key, "rl:global:pad");
    let tomb_batch = &batches[1];
    assert_eq!(
        tomb_batch.ops.len(),
        2,
        "companion logical Remove and bumped delivery marker must occupy the second batch"
    );
    assert!(
        tomb_batch.ops.iter().all(|op| op.key == key),
        "both ops in the second batch must belong to the tombstoned key"
    );
    assert!(
        tomb_batch.ops.iter().any(|op| {
            op.key == key
                && op.tombstone
                && op.timestamp == 500
                && op.replica_id == tomb_replica.to_string()
        }),
        "relayed tombstone batch must include logical Remove@500 alongside bumped marker"
    );
    assert!(
        tomb_batch
            .ops
            .iter()
            .any(|op| op.key == key && !op.tombstone && op.timestamp > 1000),
        "relayed tombstone batch must include the bumped delivery marker"
    );

    // Simulate a pre-upgrade peer whose EpochMaxWins decoder drops tombstone-only inserts
    // (`decode_epoch_count(&op.value).is_none()`), while still acking the whole batch first.
    let wire_batches = build_log_batches(&log, &acked, MAX_STREAM_CHUNK_BYTES);
    for batch in wire_batches {
        let legacy_ops = batch
            .ops
            .iter()
            .filter(|op| op.tombstone || decode_epoch_count(&op.value).is_some())
            .cloned()
            .collect();
        let ack_ops: Vec<Operation> = batch
            .ops
            .iter()
            .filter_map(|op| {
                let replica = crate::crdt_kv::ReplicaId::from_string(&op.replica_id).ok()?;
                Some(if op.tombstone {
                    Operation::remove(op.key.clone(), op.timestamp, replica)
                } else {
                    Operation::insert(op.key.clone(), op.value.clone(), op.timestamp, replica)
                })
            })
            .collect();
        acked.merge_max(&CrdtWatermark::from_ops(&ack_ops));
        dispatch_crdt_batch(&old_peer, CrdtBatch { ops: legacy_ops });
    }
    assert_eq!(
        old_ns.get(key),
        None,
        "pre-upgrade peer must delete key when relayed tombstone batch carries logical Remove"
    );
    assert!(
        pending_ops(&relay, &acked).is_empty(),
        "relay watermark must settle after pre-upgrade peer acks batch"
    );
}

#[test]
fn epoch_max_wins_legacy_ack_receives_remove_after_unrelated_gc() {
    use crate::crdt_kv::ReplicaId;

    let relay_a = ReplicaId::from_string("00000000-0000-0000-0000-000000000001").unwrap();
    let replica_b = ReplicaId::from_string("00000000-0000-0000-0000-000000000002").unwrap();
    let writer_w = ReplicaId::from_string("00000000-0000-0000-0000-000000000003").unwrap();
    assert!(replica_b > relay_a);

    let relay = CrdtOrMap::with_replica_id(relay_a);
    relay.register_merge_strategy("rl:".to_string(), MergeStrategy::EpochMaxWins);
    let peer = CrdtOrMap::new();
    peer.register_merge_strategy("rl:".to_string(), MergeStrategy::EpochMaxWins);

    relay.remove("rl:x");
    assert_eq!(relay.gc_tombstones_with_grace(std::time::Duration::ZERO), 1);

    let key = "rl:k";
    let mut insert_log = OperationLog::new();
    insert_log.append(Operation::insert(
        key.to_string(),
        encode_epoch_count(100, 0).to_vec(),
        1,
        writer_w,
    ));
    relay.merge(&insert_log);

    let deliver_with_legacy_ack =
        |log: &OperationLog, peer: &CrdtOrMap, acked: &mut CrdtWatermark| {
            for batch in build_log_batches(log, acked, MAX_STREAM_CHUNK_BYTES) {
                let mut peer_log = OperationLog::new();
                let mut ack_entries = Vec::new();
                for op in batch.ops {
                    let replica = ReplicaId::from_string(&op.replica_id).unwrap();
                    let parsed = if op.tombstone {
                        Operation::remove(op.key.clone(), op.timestamp, replica)
                    } else {
                        Operation::insert(op.key.clone(), op.value, op.timestamp, replica)
                    };
                    peer_log.append(parsed);
                    ack_entries.push(CrdtKeyVersion {
                        key: op.key,
                        version: op.timestamp,
                        replica_id: String::new(),
                    });
                }
                peer.merge(&peer_log);
                acked.merge_max(&crdt_ack_to_watermark(CrdtAck {
                    entries: ack_entries,
                }));
            }
        };

    let mut acked = CrdtWatermark::new();
    deliver_with_legacy_ack(&relay.get_operation_log(), &peer, &mut acked);
    assert_eq!(
        peer.get(key).and_then(|v| decode_epoch_count(&v)),
        Some(EpochCount {
            epoch: 100,
            count: 0,
        })
    );
    assert_eq!(acked.get(key), Some((3, ReplicaId::MAX)));

    let mut remove_log = OperationLog::new();
    remove_log.append(Operation::remove(key.to_string(), 3, replica_b));
    relay.merge(&remove_log);
    assert_eq!(relay.get(key), None);

    let after_log = relay.get_operation_log();
    assert!(
        after_log.operations().iter().any(|op| acked.allows(op)),
        "Remove@(3, B) must bump past legacy timestamp-only ACK (3, MAX)"
    );
    let remove_batches = build_log_batches(&after_log, &acked, MAX_STREAM_CHUNK_BYTES);
    assert!(
        remove_batches.iter().any(|batch| {
            batch.ops.iter().any(|op| {
                op.key == key
                    && op.tombstone
                    && op.timestamp == 3
                    && op.replica_id == replica_b.to_string()
            }) && batch
                .ops
                .iter()
                .any(|op| op.key == key && !op.tombstone && op.timestamp > 3)
        }),
        "bumped deletion must pair logical Remove@(3, B) with a marker above timestamp 3"
    );
    deliver_with_legacy_ack(&after_log, &peer, &mut acked);
    assert_eq!(
        peer.get(key),
        None,
        "legacy peer must converge to deleted state after Remove@(3, B)"
    );
    assert!(
        relay
            .get_operation_log()
            .operations()
            .iter()
            .all(|op| !acked.allows(op)),
        "relay watermark must settle after legacy peer acks bumped deletion"
    );
}

#[test]
fn epoch_max_wins_rejects_oversized_keys_without_notification_or_ack() {
    use crate::crdt_kv::ReplicaId;

    let relay = MeshKV::new("node-relay".to_string());
    let r_ns = relay.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let mut sub = r_ns.subscribe("");

    let key_6m = format!("rl:{}", "a".repeat(6 * 1024 * 1024));
    r_ns.put(&key_6m, encode_epoch_count(1, 0).to_vec());
    assert_eq!(
        r_ns.get(&key_6m),
        None,
        "oversized local EpochMaxWins put must be rejected"
    );
    assert!(
        matches!(sub.receiver.try_recv(), Err(TryRecvError::Empty)),
        "rejected oversized local put must not emit a false deletion notification"
    );
    assert!(
        relay.collect_round_batch().crdt_ops.is_empty(),
        "rejected oversized local put must not enter operation log"
    );

    r_ns.delete(&key_6m);
    assert!(
        matches!(sub.receiver.try_recv(), Err(TryRecvError::Empty)),
        "rejected oversized local delete must not emit a deletion notification"
    );
    assert!(
        relay.collect_round_batch().crdt_ops.is_empty(),
        "rejected oversized local delete must not record a tombstone"
    );

    let key_near_10m = format!("rl:{}", "b".repeat(MAX_MESSAGE_SIZE - 100 - 3));
    let r_ok = ReplicaId::new();
    let ok_op = Operation::insert(
        "rl:ok".to_string(),
        encode_epoch_count(7, 0).to_vec(),
        10,
        r_ok,
    );
    let mut mixed_ack = CrdtWatermark::new();
    for batch in build_crdt_batches(
        &[
            Operation::insert(
                key_6m.clone(),
                encode_epoch_count(100, 0).to_vec(),
                20,
                ReplicaId::new(),
            ),
            Operation::remove(key_near_10m.clone(), 500, ReplicaId::new()),
            ok_op.clone(),
        ],
        MAX_STREAM_CHUNK_BYTES,
    ) {
        mixed_ack.merge_max(&dispatch_crdt_batch(&relay, batch));
    }
    assert_eq!(
        mixed_ack.get(&key_6m),
        None,
        "rejected 6 MiB remote EpochMaxWins op must not be ACKed"
    );
    assert_eq!(
        mixed_ack.get(&key_near_10m),
        None,
        "rejected near-10 MiB remote EpochMaxWins remove must not be ACKed"
    );
    assert_eq!(
        mixed_ack.get("rl:ok"),
        Some((10, r_ok)),
        "admitted remote EpochMaxWins op in the same batch must still be ACKed"
    );
    assert_eq!(r_ns.get(&key_6m), None);
    assert_eq!(r_ns.get(&key_near_10m), None);
    assert_eq!(
        r_ns.get("rl:ok").and_then(|v| decode_epoch_count(&v)),
        Some(EpochCount { epoch: 7, count: 0 })
    );
    let (ev_key, ev_val) = sub.receiver.try_recv().expect("valid remote op notifies");
    assert_eq!(ev_key, "rl:ok");
    assert!(ev_val.is_some());
    assert!(
        matches!(sub.receiver.try_recv(), Err(TryRecvError::Empty)),
        "rejected remote ops must not emit subscriber notifications"
    );

    let replay_batch = build_crdt_batches(&[ok_op], MAX_STREAM_CHUNK_BYTES)
        .pop()
        .expect("single replay batch");
    let replay_ack = dispatch_crdt_batch(&relay, replay_batch);
    assert_eq!(
        replay_ack.get("rl:ok"),
        Some((10, r_ok)),
        "valid replay of an admitted op must still be ACKed"
    );
}

#[test]
fn epoch_max_wins_relayed_tombstone_no_starvation_under_one_slot_backpressure() {
    use parking_lot::RwLock;
    use tokio::sync::mpsc;

    use crate::{
        crdt_kv::ReplicaId,
        service::gossip::{stream_message::Payload as StreamPayload, StreamMessage},
        transport::peer_stream::{send_round, RoundOutcome, SenderState},
    };

    let relay = MeshKV::new("node-relay".to_string());
    let r_ns = relay.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);
    let old_peer = MeshKV::new("node-old".to_string());
    let old_ns = old_peer.configure_crdt_prefix("rl:", MergeStrategy::EpochMaxWins);

    let push_op = |target: &MeshKV, op: Operation| {
        for batch in build_crdt_batches(&[op], MAX_STREAM_CHUNK_BYTES) {
            dispatch_crdt_batch(target, batch);
        }
    };

    push_op(
        &relay,
        Operation::insert(
            "rl:clock".to_string(),
            encode_epoch_count(1, 0).to_vec(),
            1000,
            ReplicaId::new(),
        ),
    );
    let key_6m = format!("rl:{}", "x".repeat(6 * 1024 * 1024));
    push_op(
        &relay,
        Operation::insert(
            key_6m.clone(),
            encode_epoch_count(100, 0).to_vec(),
            20,
            ReplicaId::new(),
        ),
    );
    let mut acked = CrdtWatermark::new();
    deliver_crdt_watermarked(&relay, &old_peer, &mut acked);
    push_op(
        &relay,
        Operation::insert(
            key_6m.clone(),
            encode_epoch_count(200, 0).to_vec(),
            1,
            ReplicaId::new(),
        ),
    );
    deliver_crdt_watermarked(&relay, &old_peer, &mut acked);
    push_op(
        &relay,
        Operation::remove(key_6m.clone(), 500, ReplicaId::new()),
    );
    r_ns.put("rl:after", encode_epoch_count(9, 0).to_vec());

    let round = Arc::new(relay.collect_round_batch());
    let acked_lock = RwLock::new(acked);
    let (tx, mut rx) = mpsc::channel::<StreamMessage>(1);
    let mut state = SenderState::default();
    let mut seq = 0u64;
    for _ in 0..4 {
        let outcome = send_round(
            &mut state,
            &round,
            Some("node-old"),
            &acked_lock,
            "node-relay",
            &mut || {
                seq += 1;
                seq
            },
            &tx,
        );
        assert_eq!(outcome, RoundOutcome::Sent);
        if let Ok(msg) = rx.try_recv() {
            assert!(msg.encoded_len() <= MAX_MESSAGE_SIZE);
            if let Some(StreamPayload::CrdtBatch(batch)) = msg.payload {
                let ack = dispatch_crdt_batch(&old_peer, batch);
                acked_lock.write().merge_max(&ack);
            }
        }
    }
    assert_eq!(
        old_ns.get("rl:after").and_then(|v| decode_epoch_count(&v)),
        Some(EpochCount { epoch: 9, count: 0 }),
        "repeated one-slot send_round calls must deliver subsequent updates without starvation"
    );

    // Exercise the exact max-allowed EpochMaxWins key through repeated one-slot send_round calls.
    let max_key_len = (MAX_STREAM_CHUNK_BYTES - 160) / 2;
    let key_max = format!("rl:{}", "m".repeat(max_key_len - 3));
    let key_over = format!("rl:{}", "o".repeat(max_key_len - 2));
    assert_eq!(key_max.len(), max_key_len);
    assert_eq!(key_over.len(), max_key_len + 1);
    let over_ack = dispatch_crdt_batch(
        &relay,
        build_crdt_batches(
            &[Operation::insert(
                key_over.clone(),
                encode_epoch_count(1, 0).to_vec(),
                10,
                ReplicaId::new(),
            )],
            MAX_STREAM_CHUNK_BYTES,
        )
        .pop()
        .expect("single batch"),
    );
    assert_eq!(over_ack.get(&key_over), None);

    push_op(
        &relay,
        Operation::insert(
            key_max.clone(),
            encode_epoch_count(100, 0).to_vec(),
            20,
            ReplicaId::new(),
        ),
    );
    let mut acked_max = acked_lock.read().clone();
    deliver_crdt_watermarked(&relay, &old_peer, &mut acked_max);
    push_op(
        &relay,
        Operation::insert(
            key_max.clone(),
            encode_epoch_count(200, 0).to_vec(),
            1,
            ReplicaId::new(),
        ),
    );
    deliver_crdt_watermarked(&relay, &old_peer, &mut acked_max);
    assert_eq!(
        old_ns.get(&key_max).and_then(|v| decode_epoch_count(&v)),
        Some(EpochCount {
            epoch: 200,
            count: 0,
        })
    );

    let tomb_replica = ReplicaId::new();
    push_op(
        &relay,
        Operation::remove(key_max.clone(), 500, tomb_replica),
    );
    r_ns.put("rl:follow", encode_epoch_count(42, 0).to_vec());

    let round2 = Arc::new(relay.collect_round_batch());
    let acked_lock2 = RwLock::new(acked_max);
    let (tx2, mut rx2) = mpsc::channel::<StreamMessage>(1);
    let mut state2 = SenderState::default();
    let mut saw_paired_tombstone = false;
    for _ in 0..4 {
        let outcome = send_round(
            &mut state2,
            &round2,
            Some("node-old"),
            &acked_lock2,
            "node-relay",
            &mut || {
                seq += 1;
                seq
            },
            &tx2,
        );
        assert_eq!(outcome, RoundOutcome::Sent);
        if let Ok(msg) = rx2.try_recv() {
            let max_seq_len = wrap_crdt_batch(
                match msg.payload.clone() {
                    Some(StreamPayload::CrdtBatch(b)) => b,
                    _ => panic!("expected CrdtBatch"),
                },
                u64::MAX,
                "node-relay",
            )
            .encoded_len();
            assert!(
                max_seq_len <= MAX_MESSAGE_SIZE,
                "paired max-key frame {max_seq_len} bytes must not exceed MAX_MESSAGE_SIZE ({MAX_MESSAGE_SIZE})"
            );
            let Some(StreamPayload::CrdtBatch(batch)) = msg.payload else {
                panic!("expected CrdtBatch");
            };
            if batch.ops.iter().any(|op| op.key == key_max) {
                assert_eq!(
                    batch.ops.len(),
                    2,
                    "max-allowed relayed tombstone pair must travel atomically in one frame"
                );
                assert!(batch.ops[0].tombstone && batch.ops[0].timestamp == 500);
                assert!(!batch.ops[1].tombstone && batch.ops[1].timestamp > 1000);
                saw_paired_tombstone = true;
            }
            let legacy_ops = batch
                .ops
                .iter()
                .filter(|op| op.tombstone || decode_epoch_count(&op.value).is_some())
                .cloned()
                .collect();
            let ack_ops: Vec<Operation> = batch
                .ops
                .iter()
                .filter_map(|op| {
                    let replica = ReplicaId::from_string(&op.replica_id).ok()?;
                    Some(if op.tombstone {
                        Operation::remove(op.key.clone(), op.timestamp, replica)
                    } else {
                        Operation::insert(op.key.clone(), op.value.clone(), op.timestamp, replica)
                    })
                })
                .collect();
            acked_lock2
                .write()
                .merge_max(&CrdtWatermark::from_ops(&ack_ops));
            dispatch_crdt_batch(&old_peer, CrdtBatch { ops: legacy_ops });
        }
    }
    assert!(saw_paired_tombstone);
    assert_eq!(old_ns.get(&key_max), None);
    assert_eq!(
        old_ns.get("rl:follow").and_then(|v| decode_epoch_count(&v)),
        Some(EpochCount {
            epoch: 42,
            count: 0,
        }),
        "subsequent update must be delivered on the next one-slot tick without starvation"
    );
    assert!(pending_ops(&relay, &acked_lock2.read()).is_empty());
}

#[test]
fn lww_large_insert_with_tombstone_marker_bytes_never_emits_companion_remove() {
    use parking_lot::RwLock;
    use tokio::sync::mpsc;

    use crate::{
        crdt_kv::ReplicaId,
        service::gossip::{stream_message::Payload as StreamPayload, StreamMessage},
        transport::peer_stream::{send_round, RoundOutcome, SenderState},
    };

    let sender = MeshKV::new("node-sender".to_string());
    let peer = MeshKV::new("node-peer".to_string());
    let s_cfg = sender.configs();
    let p_cfg = peer.configs();

    let key = format!("config:{}", "c".repeat(6 * 1024 * 1024));
    s_cfg.put(&key, b"v1".to_vec());
    let mut acked = CrdtWatermark::new();
    deliver_crdt_watermarked(&sender, &peer, &mut acked);
    assert_eq!(p_cfg.get(&key), Some(b"v1".to_vec()));

    let mut sub = p_cfg.subscribe("");
    s_cfg.put("config:bump-clock", b"tick".to_vec());
    deliver_crdt_watermarked(&sender, &peer, &mut acked);
    let _ = sub.receiver.try_recv();

    let mut marker_shaped = Vec::with_capacity(40);
    marker_shaped.extend_from_slice(b"\xffSMG_EMW_TOMB_V1");
    marker_shaped.extend_from_slice(&2u64.to_be_bytes());
    marker_shaped.extend_from_slice(&[0x42u8; 16]);
    assert_eq!(marker_shaped.len(), 40);
    let _ = ReplicaId::new();
    s_cfg.put(&key, marker_shaped.clone());

    let round = Arc::new(sender.collect_round_batch());
    let acked_lock = RwLock::new(acked);
    let (tx, mut rx) = mpsc::channel::<StreamMessage>(1);
    let mut state = SenderState::default();
    let mut seq = 0u64;
    let outcome = send_round(
        &mut state,
        &round,
        Some("node-peer"),
        &acked_lock,
        "node-sender",
        &mut || {
            seq += 1;
            seq
        },
        &tx,
    );
    assert_eq!(outcome, RoundOutcome::Sent);
    let msg = rx
        .try_recv()
        .expect("send_round must emit the LWW insert frame");
    let Some(StreamPayload::CrdtBatch(batch)) = msg.payload else {
        panic!("expected CrdtBatch");
    };
    assert_eq!(
        batch.ops.len(),
        1,
        "LWW insert must never generate a companion Remove"
    );
    assert!(
        !batch.ops[0].tombstone,
        "LWW insert with marker-shaped bytes must not emit a Remove frame"
    );
    dispatch_crdt_batch(&peer, batch);
    assert_eq!(p_cfg.get(&key), Some(marker_shaped.clone()));
    let (ev_key, ev_val) = sub
        .receiver
        .try_recv()
        .expect("peer subscriber must receive the updated LWW value");
    assert_eq!(ev_key, key);
    assert_eq!(
        ev_val.map(|v| flatten(&v)),
        Some(marker_shaped.clone()),
        "peer must not receive a spurious deletion notification"
    );

    // Small LWW keys with marker-shaped values must not emit a companion Remove either,
    // while a non-`rl:` EpochMaxWins prefix (`tree:clear:`) still pairs its companion Remove.
    s_cfg.put("config:small", marker_shaped.clone());
    let small_log = sender.collect_round_batch().crdt_ops;
    let small_batches =
        build_log_batches(&small_log, &CrdtWatermark::new(), MAX_STREAM_CHUNK_BYTES);
    assert!(
        small_batches
            .iter()
            .flat_map(|b| &b.ops)
            .all(|op| !op.tombstone),
        "no LWW op may generate a companion Remove"
    );

    let _tc_ns = sender.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let tc_peer = MeshKV::new("node-tc-peer".to_string());
    let _tc_peer_ns = tc_peer.configure_crdt_prefix("tree:clear:", MergeStrategy::EpochMaxWins);
    let tc_key = "tree:clear:w1";
    for op in [
        Operation::insert(
            "tree:clear:clock".to_string(),
            encode_epoch_count(1, 0).to_vec(),
            1000,
            ReplicaId::new(),
        ),
        Operation::insert(
            tc_key.to_string(),
            encode_epoch_count(100, 0).to_vec(),
            20,
            ReplicaId::new(),
        ),
    ] {
        for batch in build_crdt_batches(&[op], MAX_STREAM_CHUNK_BYTES) {
            dispatch_crdt_batch(&sender, batch);
        }
    }
    let mut tc_acked = CrdtWatermark::new();
    deliver_crdt_watermarked(&sender, &tc_peer, &mut tc_acked);
    for batch in build_crdt_batches(
        &[Operation::insert(
            tc_key.to_string(),
            encode_epoch_count(200, 0).to_vec(),
            1,
            ReplicaId::new(),
        )],
        MAX_STREAM_CHUNK_BYTES,
    ) {
        dispatch_crdt_batch(&sender, batch);
    }
    deliver_crdt_watermarked(&sender, &tc_peer, &mut tc_acked);
    for batch in build_crdt_batches(
        &[Operation::remove(tc_key.to_string(), 500, ReplicaId::new())],
        MAX_STREAM_CHUNK_BYTES,
    ) {
        dispatch_crdt_batch(&sender, batch);
    }
    let tc_log = sender.collect_round_batch().crdt_ops;
    let tc_batches = build_log_batches(&tc_log, &tc_acked, MAX_STREAM_CHUNK_BYTES);
    assert!(
        tc_batches.iter().any(|b| {
            b.ops
                .iter()
                .any(|o| o.key == tc_key && o.tombstone && o.timestamp == 500)
                && b.ops
                    .iter()
                    .any(|o| o.key == tc_key && !o.tombstone && o.timestamp > 1000)
        }),
        "tree:clear: EpochMaxWins relayed tombstone must still pair logical Remove@500 with marker"
    );
}
