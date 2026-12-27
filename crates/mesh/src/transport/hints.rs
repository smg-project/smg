//! Best-effort broadcasts between regular `sync_stream` rounds. One bounded
//! ring per node, one cursor per identified peer, no replay on reconnect.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use bytes::Bytes;
use tokio::{
    sync::{broadcast, mpsc},
    time::Interval,
};

use super::{chunking::next_generation, sync_stream::wrap_stream_batch};
use crate::service::gossip::{StreamBatch, StreamEntry, StreamMessage};

const HINT_CAPACITY: usize = 128;
const MAX_HINT_BYTES: usize = 512;
const MAX_READY_HINTS: usize = 16;

// Only HintBus can construct a hint. Cloning under the broadcast slot lock
// takes references, never allocates a per-peer String or copies the payload.
#[derive(Clone)]
struct Hint {
    key: Arc<str>,
    generation: u64,
    data: Bytes,
}

#[derive(Clone)]
pub(crate) struct HintBus {
    tx: broadcast::Sender<Hint>,
    // Avoid locking broadcast's tail for a receiver_count() check on every
    // request. The send itself remains authoritative if a stream just left.
    receivers: Arc<AtomicUsize>,
}

impl HintBus {
    pub(crate) fn new() -> Self {
        Self {
            tx: broadcast::Sender::new(HINT_CAPACITY),
            receivers: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub(crate) fn has_receivers(&self) -> bool {
        self.receivers.load(Ordering::Relaxed) != 0
    }

    pub(crate) fn publish(&self, key: &str, value: Bytes) -> bool {
        if key.len().saturating_add(value.len()) > MAX_HINT_BYTES || !self.has_receivers() {
            return false;
        }
        self.tx
            .send(Hint {
                key: Arc::from(key),
                generation: next_generation(),
                // A tiny Bytes slice must not pin an arbitrarily large backing
                // allocation in the ring or in a stalled peer's output queue.
                data: Bytes::copy_from_slice(&value),
            })
            .is_ok()
    }

    pub(crate) fn subscribe(&self, peer: &str) -> Option<PeerHints> {
        if peer.is_empty() {
            return None;
        }
        let rx = self.tx.subscribe();
        self.receivers.fetch_add(1, Ordering::Relaxed);
        Some(PeerHints {
            rx,
            receivers: self.receivers.clone(),
        })
    }
}

pub(crate) struct PeerHints {
    rx: broadcast::Receiver<Hint>,
    receivers: Arc<AtomicUsize>,
}

impl Drop for PeerHints {
    fn drop(&mut self) {
        self.receivers.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The two existing senders wait here instead of sleeping until the next
/// tick. `false` means the output closed. Hints never reset the interval,
/// advance a round watermark, or wait for channel space.
pub(crate) async fn wait_for_round<T>(
    interval: &mut Interval,
    hints: &mut Option<PeerHints>,
    tx: &mpsc::Sender<T>,
    self_name: &str,
    next_sequence: &mut impl FnMut() -> u64,
    envelope: fn(StreamMessage) -> T,
) -> bool {
    while let Some(peer) = hints.as_mut() {
        let first = tokio::select! {
            biased;
            _ = interval.tick() => return !tx.is_closed(),
            hint = peer.rx.recv() => match hint {
                Ok(first) => first,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            },
        };
        if tx.is_closed() {
            return false;
        }
        // Bound both the work per wake and the output occupancy. Even a
        // congested peer consumes its ready burst, without building a frame.
        let ready = std::iter::once(first)
            .chain(std::iter::from_fn(|| peer.rx.try_recv().ok()))
            .take(MAX_READY_HINTS);
        let reserve = tx.max_capacity() - tx.max_capacity() / 4;
        if tx.capacity() <= reserve {
            ready.for_each(drop);
            continue;
        }
        let entries = ready
            .map(|hint| StreamEntry {
                key: hint.key.as_ref().to_owned(),
                generation: hint.generation,
                chunk_index: 0,
                total_chunks: 1,
                data: hint.data,
            })
            .collect();
        // Acks can race the initial check. Reserve non-blockingly and verify
        // the remaining headroom *after* taking the slot.
        if let Ok(permit) = tx.try_reserve() {
            if tx.capacity() >= reserve {
                let batch = StreamBatch { entries };
                permit.send(envelope(wrap_stream_batch(
                    batch,
                    next_sequence(),
                    self_name,
                )));
            }
        }
    }
    // No KV, not yet identified, or bus closed: only the normal clock wakes us.
    *hints = None;
    interval.tick().await;
    !tx.is_closed()
}

#[cfg(test)]
#[path = "../../tests/unit/transport/hints/tests.rs"]
mod tests;
