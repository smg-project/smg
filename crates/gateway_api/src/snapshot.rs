use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use arc_swap::{ArcSwap, Guard};
use tokio::sync::watch;

use crate::compiler::CompiledGatewayState;

#[derive(Clone, Debug)]
pub struct GatewaySnapshotHandle {
    current: Arc<ArcSwap<CompiledGatewayState>>,
    version: watch::Receiver<u64>,
}

impl GatewaySnapshotHandle {
    pub fn load(&self) -> Guard<Arc<CompiledGatewayState>> {
        self.current.load()
    }

    pub fn load_full(&self) -> Arc<CompiledGatewayState> {
        self.current.load_full()
    }

    /// The version of the current state; 0 until the first compile.
    pub fn version(&self) -> u64 {
        *self.version.borrow()
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.version.clone()
    }
}

#[derive(Debug)]
pub struct GatewaySnapshotPublisher {
    current: Arc<ArcSwap<CompiledGatewayState>>,
    version: watch::Sender<u64>,
}

impl GatewaySnapshotPublisher {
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

/// Whether this replica holds leadership and may write status; every replica compiles and serves.
pub trait Leadership: Send + Sync {
    fn is_leader(&self) -> bool;
}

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
