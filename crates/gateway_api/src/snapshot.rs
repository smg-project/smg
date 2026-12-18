//! The shared, swappable snapshot of the compiled state, and the
//! leadership predicate that gates status writes.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use arc_swap::{ArcSwap, Guard};
use tokio::sync::watch;

use crate::compiler::CompiledGatewayState;

/// The reading side of the compiled state: a lock-free load for the
/// request path, and a version counter to wait on for changes.
#[derive(Clone, Debug)]
pub struct GatewaySnapshotHandle {
    current: Arc<ArcSwap<CompiledGatewayState>>,
    version: watch::Receiver<u64>,
}

impl GatewaySnapshotHandle {
    /// The current state, without taking a lock.
    pub fn load(&self) -> Guard<Arc<CompiledGatewayState>> {
        self.current.load()
    }

    /// The current state, as an owned reference.
    pub fn load_full(&self) -> Arc<CompiledGatewayState> {
        self.current.load_full()
    }

    /// The version of the current state; 0 until the first compile.
    pub fn version(&self) -> u64 {
        *self.version.borrow()
    }

    /// A receiver that wakes on each new version.
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.version.clone()
    }
}

/// The writing side of the compiled state.
#[derive(Debug)]
pub struct GatewaySnapshotPublisher {
    current: Arc<ArcSwap<CompiledGatewayState>>,
    version: watch::Sender<u64>,
}

impl GatewaySnapshotPublisher {
    /// Swap in a new state and wake the subscribers. Returns its version.
    pub fn publish(&self, state: impl Into<Arc<CompiledGatewayState>>) -> u64 {
        self.current.store(state.into());
        let mut version = 0;
        self.version.send_modify(|v| {
            *v += 1;
            version = *v;
        });
        version
    }
}

/// A publisher and a handle sharing one empty state.
pub fn snapshot_channel() -> (GatewaySnapshotPublisher, GatewaySnapshotHandle) {
    let current = Arc::new(ArcSwap::from_pointee(CompiledGatewayState::default()));
    let (tx, rx) = watch::channel(0);
    (
        GatewaySnapshotPublisher {
            current: current.clone(),
            version: tx,
        },
        GatewaySnapshotHandle {
            current,
            version: rx,
        },
    )
}

/// Whether this replica holds leadership and may write status. Every
/// replica compiles and serves; only the leader writes.
pub trait Leadership: Send + Sync {
    /// Whether this replica is the leader now.
    fn is_leader(&self) -> bool;
}

/// A replica that always leads, for single-replica deployments.
#[derive(Clone, Copy, Debug, Default)]
pub struct AlwaysLeader;

impl Leadership for AlwaysLeader {
    fn is_leader(&self) -> bool {
        true
    }
}

impl Leadership for AtomicBool {
    fn is_leader(&self) -> bool {
        self.load(Ordering::Acquire)
    }
}

impl Leadership for watch::Receiver<bool> {
    fn is_leader(&self) -> bool {
        *self.borrow()
    }
}

/// Leadership read from a closure, such as a lease elector's accessor.
pub struct LeadershipFn<F>(pub F);

impl<F: Fn() -> bool + Send + Sync> Leadership for LeadershipFn<F> {
    fn is_leader(&self) -> bool {
        (self.0)()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compiler::CompiledGateway, ObjectKey};

    #[test]
    fn publish_swaps_and_bumps_the_version() {
        let (publisher, handle) = snapshot_channel();
        assert_eq!(handle.version(), 0);
        assert!(handle.load().gateways.is_empty());
        let mut rx = handle.subscribe();
        let state = CompiledGatewayState {
            gateways: vec![CompiledGateway {
                key: ObjectKey::new("ns", "gw"),
                backend_client_certificate: None,
                backend_client_certificate_error: None,
            }],
            ..Default::default()
        };
        assert_eq!(publisher.publish(state), 1);
        assert!(rx.has_changed().unwrap());
        assert_eq!(*rx.borrow_and_update(), 1);
        assert_eq!(handle.load_full().gateways.len(), 1);
    }

    #[test]
    fn leadership_sources() {
        assert!(AlwaysLeader.is_leader());
        let flag = AtomicBool::new(false);
        assert!(!flag.is_leader());
        flag.store(true, Ordering::Release);
        assert!(flag.is_leader());
        let (tx, rx) = watch::channel(false);
        assert!(!rx.is_leader());
        tx.send(true).unwrap();
        assert!(rx.is_leader());
        assert!(LeadershipFn(|| true).is_leader());
    }
}
