use std::sync::Arc;

use parking_lot::RwLock;
use tokio::sync::mpsc::{self, error::TrySendError};
use tokio_stream::StreamExt;
use tonic::Status;
use tracing as log;

use crate::{
    crdt_kv::CrdtWatermark,
    kv::{MeshKV, RoundBatch},
    service::gossip::{
        stream_message::Payload as StreamPayload, StreamBatch, StreamMessage, StreamMessageType,
    },
    transport::{
        crdt_batch::{
            build_tagged_crdt_batches, crdt_ack_to_watermark, dispatch_crdt_batch, wrap_crdt_ack,
            wrap_crdt_batch,
        },
        limits::{MAX_STREAM_CHUNK_BYTES, STREAM_IDLE_TIMEOUT},
        sync_stream::{build_peer_stream_batches, dispatch_stream_batch, wrap_stream_batch},
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SinkError {
    /// Drop the frame without ending the stream.
    Full,
    Closed,
}

pub(crate) trait StreamSink: Send + Sync + 'static {
    fn try_send(&self, msg: StreamMessage) -> Result<(), SinkError>;
}

fn sink_error<T>(err: TrySendError<T>) -> SinkError {
    match err {
        TrySendError::Full(_) => SinkError::Full,
        TrySendError::Closed(_) => SinkError::Closed,
    }
}

impl StreamSink for mpsc::Sender<StreamMessage> {
    fn try_send(&self, msg: StreamMessage) -> Result<(), SinkError> {
        mpsc::Sender::try_send(self, msg).map_err(sink_error)
    }
}

impl StreamSink for mpsc::Sender<Result<StreamMessage, Status>> {
    fn try_send(&self, msg: StreamMessage) -> Result<(), SinkError> {
        mpsc::Sender::try_send(self, Ok(msg)).map_err(sink_error)
    }
}

#[derive(Debug, Default)]
pub(crate) struct SenderState {
    last_stream_batch: Option<Arc<RoundBatch>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoundOutcome {
    /// A full channel may have dropped frames even when the round returns `Sent`.
    Sent,
    Closed,
}

/// Emits CRDT ops before stream batches so same-round CRDT updates arrive ahead of stream deltas;
/// only `CrdtAck` advances the watermark, so unacked ops remain eligible next round.
pub(crate) fn send_round<S: StreamSink>(
    state: &mut SenderState,
    stream_batch: &Arc<RoundBatch>,
    peer: Option<&str>,
    acked: &RwLock<CrdtWatermark>,
    self_name: &str,
    next_sequence: &mut impl FnMut() -> u64,
    sink: &S,
) -> RoundOutcome {
    let acked = acked.read();
    let log = &stream_batch.crdt_ops;
    let crdt_batches = build_tagged_crdt_batches(
        log.operations()
            .iter()
            .enumerate()
            .filter_map(|(i, op)| acked.allows(op).then_some((op, log.is_epoch_max_wins(i)))),
        MAX_STREAM_CHUNK_BYTES,
    );
    drop(acked);
    let mut crdt_backpressured = false;
    for crdt_batch in crdt_batches {
        match sink.try_send(wrap_crdt_batch(crdt_batch, next_sequence(), self_name)) {
            Ok(()) => {}
            Err(SinkError::Full) => {
                log::debug!(
                    peer = peer.unwrap_or_default(),
                    "crdt batch dropped on backpressure"
                );
                crdt_backpressured = true;
                break;
            }
            Err(SinkError::Closed) => return RoundOutcome::Closed,
        }
    }

    let tick = plan_sender_tick(state.last_stream_batch.as_ref(), stream_batch, peer);
    if let SenderTick::Emit(batches) = tick {
        state.last_stream_batch = Some(Arc::clone(stream_batch));
        if crdt_backpressured {
            return RoundOutcome::Sent;
        }
        for batch in batches {
            match sink.try_send(wrap_stream_batch(batch, next_sequence(), self_name)) {
                Ok(()) => {}
                Err(SinkError::Full) => {
                    log::debug!(
                        peer = peer.unwrap_or_default(),
                        "stream batch dropped on backpressure"
                    );
                    // TODO(metrics): bump stream_dropped_on_backpressure
                    break;
                }
                Err(SinkError::Closed) => return RoundOutcome::Closed,
            }
        }
    }

    RoundOutcome::Sent
}

pub(crate) async fn next_frame(
    incoming: &mut tonic::Streaming<StreamMessage>,
    peer: &str,
) -> Option<StreamMessage> {
    match tokio::time::timeout(STREAM_IDLE_TIMEOUT, incoming.next()).await {
        Ok(Some(Ok(msg))) => Some(msg),
        Ok(Some(Err(e))) => {
            log::error!(peer = %peer, "Error receiving from sync_stream: {}", e);
            None
        }
        Ok(None) => None,
        Err(_) => {
            log::warn!(
                peer = %peer,
                "sync_stream idle timeout ({STREAM_IDLE_TIMEOUT:?}) — closing"
            );
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Frame {
    /// Handled here; read the next one.
    Continue,
    /// Only the acceptor replies. A dialer reply would start an endless exchange.
    Heartbeat,
    /// The acceptor records `success` only when the frame carries an ack payload.
    Ack {
        success: Option<bool>,
        sequence: u64,
    },
    /// The acceptor records a nack even without a payload.
    Nack { sequence: u64 },
    /// Close the stream without dispatching the payload.
    PeerMismatch,
}

pub(crate) async fn handle_frame<S: StreamSink>(
    msg: StreamMessage,
    peer: &Arc<str>,
    self_name: &str,
    mesh_kv: Option<&MeshKV>,
    acked: &RwLock<CrdtWatermark>,
    next_sequence: &mut impl FnMut() -> u64,
    sink: &S,
) -> Frame {
    let kind = msg.message_type();
    let StreamMessage {
        payload,
        sequence,
        peer_id,
        ..
    } = msg;
    if !peer.is_empty() && !peer_id.is_empty() && peer_id != peer.as_ref() {
        log::warn!(
            expected_peer_id = %peer,
            received_peer_id = %peer_id,
            "sync_stream frame peer_id conflicts with connection peer; closing stream"
        );
        return Frame::PeerMismatch;
    }
    match kind {
        StreamMessageType::Heartbeat => {
            log::trace!(peer = %peer, "Received heartbeat");
            Frame::Heartbeat
        }
        StreamMessageType::Ack => {
            let success = match payload {
                Some(StreamPayload::Ack(ack)) => Some(ack.success),
                _ => None,
            };
            Frame::Ack { success, sequence }
        }
        StreamMessageType::Nack => Frame::Nack { sequence },
        StreamMessageType::StreamBatch => {
            if let (Some(mesh_kv), Some(StreamPayload::StreamBatch(batch))) = (mesh_kv, payload) {
                let source_peer = (!peer.is_empty()).then_some(peer);
                dispatch_stream_batch(mesh_kv, source_peer, batch.entries);
            }
            Frame::Continue
        }
        StreamMessageType::CrdtBatch => {
            if let (Some(mesh_kv), Some(StreamPayload::CrdtBatch(batch))) = (mesh_kv, payload) {
                let ack = dispatch_crdt_batch(mesh_kv, batch);
                if !ack.is_empty() {
                    let _ = sink.try_send(wrap_crdt_ack(&ack, next_sequence(), self_name));
                }
            }
            Frame::Continue
        }
        StreamMessageType::CrdtAck => {
            if let Some(StreamPayload::CrdtAck(ack)) = payload {
                acked.write().merge_max(&crdt_ack_to_watermark(ack));
            }
            Frame::Continue
        }
        StreamMessageType::IncrementalUpdate
        | StreamMessageType::SnapshotRequest
        | StreamMessageType::SnapshotChunk
        | StreamMessageType::SnapshotComplete => {
            log::debug!(
                peer = %peer,
                message_type = ?kind,
                "ignoring v1 wire message (state-sync removed)",
            );
            Frame::Continue
        }
    }
}

/// Only `Emit` advances `last_stream_batch`; consuming the batch before learning the peer would
/// lose targeted entries.
#[derive(Debug)]
enum SenderTick {
    SkipPeerUnknown,
    SkipBatchUnchanged,
    Emit(Vec<StreamBatch>),
}

fn plan_sender_tick(
    last_stream_batch: Option<&Arc<RoundBatch>>,
    current_stream_batch: &Arc<RoundBatch>,
    learned_peer: Option<&str>,
) -> SenderTick {
    let peer_id = match learned_peer {
        Some(peer) if !peer.is_empty() => peer,
        _ => return SenderTick::SkipPeerUnknown,
    };
    let fresh = last_stream_batch.is_none_or(|last| !Arc::ptr_eq(last, current_stream_batch));
    if !fresh {
        return SenderTick::SkipBatchUnchanged;
    }
    SenderTick::Emit(build_peer_stream_batches(current_stream_batch, peer_id))
}

#[cfg(test)]
#[path = "../../tests/unit/transport/peer_stream/sender_tick_tests.rs"]
mod sender_tick_tests;

#[cfg(test)]
#[path = "../../tests/unit/transport/peer_stream/tests.rs"]
mod tests;
