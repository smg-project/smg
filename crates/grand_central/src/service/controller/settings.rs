use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use tracing::warn;

#[derive(Clone, Default)]
pub(super) struct Mismatches(Arc<AtomicU64>);

impl Mismatches {
    pub(super) fn count(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    pub(super) fn compare(
        &self,
        role: &str,
        peer: &str,
        received: &[u8],
        local: &[u8],
    ) -> Option<Mismatch> {
        if received.is_empty() || received == local {
            return None;
        }
        warn!(role, peer, "peer and controller settings differ");
        self.0.fetch_add(1, Ordering::Relaxed);
        Some(Mismatch(Arc::clone(&self.0)))
    }
}

/// Cancelling the stream must release its count too.
pub(super) struct Mismatch(Arc<AtomicU64>);

impl Drop for Mismatch {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}
