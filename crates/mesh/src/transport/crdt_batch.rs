//! CRDT batches and acknowledgments for `Gossip::sync_stream`. Per-key acknowledgments let
//! senders skip operations the peer already holds.

use crate::{
    crdt_kv::{CrdtWatermark, Operation, ReplicaId},
    kv::MeshKV,
    service::gossip::{
        stream_message::Payload as StreamPayload, CrdtAck, CrdtBatch, CrdtKeyVersion, CrdtOp,
        StreamMessage, StreamMessageType,
    },
};

/// The wire uses UUID text and distinguishes a removal from an empty insert by `tombstone`.
fn op_to_proto(op: &Operation) -> CrdtOp {
    match op {
        Operation::Insert {
            key,
            value,
            timestamp,
            replica_id,
        } => CrdtOp {
            key: key.clone(),
            value: value.clone(),
            tombstone: false,
            timestamp: *timestamp,
            replica_id: replica_id.to_string(),
        },
        Operation::Remove {
            key,
            timestamp,
            replica_id,
        } => CrdtOp {
            key: key.clone(),
            value: Vec::new(),
            tombstone: true,
            timestamp: *timestamp,
            replica_id: replica_id.to_string(),
        },
    }
}

fn proto_to_op(op: CrdtOp) -> Option<Operation> {
    let replica_id = ReplicaId::from_string(&op.replica_id).ok()?;
    Some(if op.tombstone {
        Operation::remove(op.key, op.timestamp, replica_id)
    } else {
        Operation::insert(op.key, op.value, op.timestamp, replica_id)
    })
}

/// Allow 24 bytes for protobuf tags, length varints, timestamp, tombstone and batch framing.
fn estimated_op_size(op: &CrdtOp) -> usize {
    op.key.len() + op.value.len() + op.replica_id.len() + 24
}

/// Budget `max_bytes` per batch by estimated encoded size. Reserve space for the envelope
/// because tonic can reject frames above `MAX_MESSAGE_SIZE` and tear down the stream.
/// An op estimated over budget goes alone as a best effort. An empty log yields no batches.
pub fn build_crdt_batches(ops: &[Operation], max_bytes: usize) -> Vec<CrdtBatch> {
    let mut out = Vec::new();
    let mut current: Vec<CrdtOp> = Vec::new();
    let mut current_bytes = 0usize;
    for op in ops {
        let proto = op_to_proto(op);
        let size = estimated_op_size(&proto);
        if !current.is_empty() && current_bytes + size > max_bytes {
            out.push(CrdtBatch {
                ops: std::mem::take(&mut current),
            });
            current_bytes = 0;
        }
        current_bytes += size;
        current.push(proto);
    }
    if !current.is_empty() {
        out.push(CrdtBatch { ops: current });
    }
    out
}

pub fn wrap_crdt_batch(batch: CrdtBatch, sequence: u64, self_name: &str) -> StreamMessage {
    StreamMessage {
        message_type: StreamMessageType::CrdtBatch as i32,
        payload: Some(StreamPayload::CrdtBatch(batch)),
        sequence,
        peer_id: self_name.to_owned(),
    }
}

/// Each key's `(version, replica_id)` must preserve the merge order `(timestamp, replica_id)`.
pub fn watermark_to_crdt_ack(watermark: &CrdtWatermark) -> CrdtAck {
    CrdtAck {
        entries: watermark
            .iter()
            .map(|(key, (version, replica))| CrdtKeyVersion {
                key: key.to_owned(),
                version,
                replica_id: replica.to_string(),
            })
            .collect(),
    }
}

/// Drop entries with malformed nonempty replica IDs. A legacy ack omits the ID, which
/// decodes as `""`. Use `ReplicaId::MAX` to suppress every op for that key at or below the
/// acked timestamp. Dropping the entry would stall that key's watermark during upgrades.
/// A nil ID would still allow resends of winners with higher replica IDs at that timestamp.
pub fn crdt_ack_to_watermark(ack: CrdtAck) -> CrdtWatermark {
    ack.entries
        .into_iter()
        .filter_map(|entry| {
            let replica = if entry.replica_id.is_empty() {
                ReplicaId::MAX
            } else {
                ReplicaId::from_string(&entry.replica_id).ok()?
            };
            Some((entry.key, (entry.version, replica)))
        })
        .collect()
}

pub fn wrap_crdt_ack(watermark: &CrdtWatermark, sequence: u64, self_name: &str) -> StreamMessage {
    StreamMessage {
        message_type: StreamMessageType::CrdtAck as i32,
        payload: Some(StreamPayload::CrdtAck(watermark_to_crdt_ack(watermark))),
        sequence,
        peer_id: self_name.to_owned(),
    }
}

/// Skip ops with invalid replica UUIDs. `MeshKV::merge_crdt_ops` handles change notifications.
/// Return the highest valid version received per key, including replays. Empty or all-invalid
/// batches yield an empty watermark. The caller should try to ack only nonempty watermarks.
pub fn dispatch_crdt_batch(mesh_kv: &MeshKV, batch: CrdtBatch) -> CrdtWatermark {
    let ops: Vec<Operation> = batch.ops.into_iter().filter_map(proto_to_op).collect();
    if ops.is_empty() {
        return CrdtWatermark::new();
    }
    let ack = CrdtWatermark::from_ops(&ops);
    mesh_kv.merge_crdt_ops(ops);
    ack
}

#[cfg(test)]
#[path = "../../tests/unit/transport/crdt_batch/tests.rs"]
mod tests;
