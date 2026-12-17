//! Stream batches and heartbeats for `Gossip::sync_stream`.

use std::sync::Arc;

use bytes::Bytes;

use crate::{
    kv::{MeshKV, RoundBatch},
    service::gossip::{
        stream_message::Payload as StreamPayload, StreamBatch, StreamEntry, StreamMessage,
        StreamMessageType,
    },
    transport::{
        chunking::{build_stream_batches, chunk_value, next_generation},
        limits::{DEFAULT_MAX_CHUNKS_PER_BATCH, MAX_STREAM_CHUNK_BYTES},
    },
};

/// Include all broadcasts and only targets matching a nonempty `peer_id`. Pass `""` for
/// broadcasts alone, even if a target is empty. Without broadcasts or matching targets,
/// return no batches. Split oversized values and limit each batch to `DEFAULT_MAX_CHUNKS_PER_BATCH`
/// chunks and `MAX_STREAM_CHUNK_BYTES` payload bytes.
pub fn build_peer_stream_batches(round_batch: &RoundBatch, peer_id: &str) -> Vec<StreamBatch> {
    let mut entries =
        Vec::with_capacity(round_batch.drain_entries.len() + round_batch.targeted_entries.len());
    for (key, value) in &round_batch.drain_entries {
        entries.extend(chunk_value(
            key.clone(),
            next_generation(),
            value.clone(),
            MAX_STREAM_CHUNK_BYTES,
        ));
    }
    if !peer_id.is_empty() {
        for (target, key, value) in &round_batch.targeted_entries {
            if target == peer_id {
                entries.extend(chunk_value(
                    key.clone(),
                    next_generation(),
                    value.clone(),
                    MAX_STREAM_CHUNK_BYTES,
                ));
            }
        }
    }
    if entries.is_empty() {
        return Vec::new();
    }
    build_stream_batches(
        entries,
        DEFAULT_MAX_CHUNKS_PER_BATCH,
        MAX_STREAM_CHUNK_BYTES,
    )
}

pub fn wrap_stream_batch(batch: StreamBatch, sequence: u64, self_name: &str) -> StreamMessage {
    StreamMessage {
        message_type: StreamMessageType::StreamBatch as i32,
        payload: Some(StreamPayload::StreamBatch(batch)),
        sequence,
        peer_id: self_name.to_owned(),
    }
}

pub fn build_heartbeat(sequence: u64, self_name: &str) -> StreamMessage {
    StreamMessage {
        message_type: StreamMessageType::Heartbeat as i32,
        payload: None,
        sequence,
        peer_id: self_name.to_owned(),
    }
}

/// Notify subscribers directly for `total_chunks == 1` and only after full reassembly for
/// multi-chunk values. Copy each payload out of the decoded frame first. A tiny `Bytes` view
/// could pin the entire batch in the assembler or a subscriber queue, defeating the assembler
/// byte cap and subscriber backpressure.
///
/// Reuse the connection's `Arc<str>` so slow subscribers don't retain a name per batch.
/// Unnamed sources share the empty peer name for reassembly.
pub(crate) fn dispatch_stream_batch(
    mesh_kv: &MeshKV,
    source_peer: Option<&Arc<str>>,
    entries: impl IntoIterator<Item = StreamEntry>,
) {
    let peer_key = source_peer.map_or("", Arc::as_ref);
    for entry in entries {
        let data = Bytes::copy_from_slice(&entry.data);
        if entry.total_chunks == 1 {
            mesh_kv.chunk_assembler().drop_pending(peer_key, &entry.key);
            mesh_kv.notify_subscribers_from(source_peer, &entry.key, Some(vec![data]));
        } else {
            let key = entry.key.clone();
            if let Some(fragments) = mesh_kv.chunk_assembler().receive_chunk(
                peer_key,
                &key,
                entry.generation,
                entry.chunk_index,
                entry.total_chunks,
                data,
            ) {
                mesh_kv.notify_subscribers_from(source_peer, &key, Some(fragments));
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/transport/sync_stream/tests.rs"]
mod tests;
