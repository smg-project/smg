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
        limits::{DEFAULT_MAX_CHUNKS_PER_BATCH, MAX_STREAM_CHUNK_BYTES, STREAM_HEARTBEAT_INTERVAL},
    },
};

/// Pass `""` for broadcasts alone; targets match only a nonempty `peer_id`.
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

/// Copy each payload out of the decoded frame: a tiny `Bytes` view could pin the whole batch,
/// defeating the assembler byte cap and subscriber backpressure.
pub(crate) async fn dispatch_stream_batch(
    mesh_kv: &MeshKV,
    source_peer: Option<&Arc<str>>,
    entries: impl IntoIterator<Item = StreamEntry>,
) {
    let peer_key = source_peer.map_or("", Arc::as_ref);
    let mut page_deadline = None;
    for entry in entries {
        let data = Bytes::copy_from_slice(&entry.data);
        let fragments = if entry.total_chunks == 1 {
            mesh_kv.chunk_assembler().drop_pending(peer_key, &entry.key);
            vec![data]
        } else {
            let Some(fragments) = mesh_kv.chunk_assembler().receive_chunk(
                peer_key,
                &entry.key,
                entry.generation,
                entry.chunk_index,
                entry.total_chunks,
                data,
            ) else {
                continue;
            };
            fragments
        };
        if entry.key.starts_with("tree:page:") {
            // Share the wait budget so a burst cannot delay heartbeats once per page.
            let deadline = page_deadline
                .get_or_insert_with(|| tokio::time::Instant::now() + STREAM_HEARTBEAT_INTERVAL);
            mesh_kv
                .notify_repair_page(source_peer, &entry.key, fragments, *deadline)
                .await;
        } else {
            mesh_kv.notify_subscribers_from(source_peer, &entry.key, Some(fragments));
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/transport/sync_stream/tests.rs"]
mod tests;
