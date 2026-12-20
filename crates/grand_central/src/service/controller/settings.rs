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
        spec_only: impl FnOnce() -> bool,
    ) -> Option<Mismatch> {
        // A SHA-256 digest; anything else is skipped like an empty one.
        if received.len() != 32 || received == local {
            return None;
        }
        warn!(
            role,
            peer,
            peer_digest = %short(received),
            local_digest = %short(local),
            "peer and controller settings differ"
        );
        self.0.fetch_add(1, Ordering::Relaxed);
        Some(Mismatch {
            count: Arc::clone(&self.0),
            spec_only: spec_only(),
        })
    }
}

fn short(digest: &[u8]) -> String {
    digest
        .iter()
        .take(8)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Cancelling the stream must release its count too.
pub(super) struct Mismatch {
    count: Arc<AtomicU64>,
    spec_only: bool,
}

impl Mismatch {
    pub(super) const fn is_spec_only(&self) -> bool {
        self.spec_only
    }
}

impl Drop for Mismatch {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::Relaxed);
    }
}
