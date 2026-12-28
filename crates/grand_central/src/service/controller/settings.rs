use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use tracing::{info, warn};

#[derive(Clone, Default)]
pub(super) struct Mismatches(Arc<AtomicU64>);

impl Mismatches {
    pub(super) fn count(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    pub(super) fn compare<F: Fn() -> bool + Send + 'static>(
        &self,
        role: &'static str,
        peer: &str,
        received: &[u8],
        local: &[u8],
        make_check: impl FnOnce() -> F,
    ) -> Option<Mismatch> {
        // A SHA-256 digest; anything else is skipped like an empty one.
        if received.len() != 32 || received == local {
            return None;
        }
        let check = make_check();
        let spec_only = check();
        warn!(
            role,
            peer,
            peer_digest = %short(received),
            local_digest = %short(local),
            spec_only,
            "peer and controller settings differ"
        );
        self.0.fetch_add(1, Ordering::Relaxed);
        Some(Mismatch {
            count: Arc::clone(&self.0),
            role,
            peer: peer.to_owned(),
            recheck: (!spec_only).then(|| Box::new(check) as Recheck),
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

type Recheck = Box<dyn Fn() -> bool + Send>;

/// Cancelling the stream must release its count too.
pub(super) struct Mismatch {
    count: Arc<AtomicU64>,
    role: &'static str,
    peer: String,
    recheck: Option<Recheck>,
}

impl Mismatch {
    pub(super) fn clear_on_convergence(slot: &mut Option<Self>) {
        if let Some(cleared) = slot.take_if(|m| m.recheck.as_ref().is_none_or(|check| check())) {
            info!(
                role = cleared.role,
                peer = %cleared.peer,
                "peer settings mismatch cleared on spec convergence"
            );
        }
    }
}

impl Drop for Mismatch {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::Relaxed);
    }
}
