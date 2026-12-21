use crate::{
    crdt_kv::{relayed_tombstone_remove, CrdtWatermark, Operation, ReplicaId},
    kv::MeshKV,
    service::gossip::{
        stream_message::Payload as StreamPayload, CrdtAck, CrdtBatch, CrdtKeyVersion, CrdtOp,
        StreamMessage, StreamMessageType,
    },
};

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

fn estimated_op_size(op: &CrdtOp) -> usize {
    op.key.len() + op.value.len() + op.replica_id.len() + 24
}

/// Reserve space for the envelope: tonic can reject frames above `MAX_MESSAGE_SIZE` and tear down
/// the stream.
pub fn build_crdt_batches(ops: &[Operation], max_bytes: usize) -> Vec<CrdtBatch> {
    let mut out = Vec::new();
    let mut current: Vec<CrdtOp> = Vec::new();
    let mut current_bytes = 0usize;
    for op in ops {
        // A pre-upgrade peer drops the marker but acks the batch before merging, so keep its
        // logical `Remove` in the same batch when the pair fits, or emit `Remove` first so
        // backpressure in `send_round` never delivers the marker ahead of the delete.
        let companion = relayed_tombstone_remove(op).map(|remove| op_to_proto(&remove));
        let proto = op_to_proto(op);
        let size = estimated_op_size(&proto) + companion.as_ref().map_or(0, estimated_op_size);
        if !current.is_empty() && current_bytes.saturating_add(size) > max_bytes {
            out.push(CrdtBatch {
                ops: std::mem::take(&mut current),
            });
            current_bytes = 0;
        }
        if let Some(remove) = companion {
            if size > max_bytes {
                out.push(CrdtBatch { ops: vec![remove] });
                out.push(CrdtBatch { ops: vec![proto] });
                continue;
            }
            current.push(remove);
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

/// An empty replica ID is a legacy ack; `ReplicaId::MAX` suppresses every op at or below the acked
/// timestamp so the key's watermark does not stall during upgrades.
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

/// Returns the highest valid version per key, including replays; the caller should ack only
/// nonempty watermarks.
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
