//! The count of gateways that the engine divides a `share: auto` by.

use std::{cell::Cell, collections::HashSet, num::NonZeroU32, time::Duration};

use smg_mesh::{gossip::NodeStatus, is_discovered, ClusterState};
use tokio::{sync::watch, task, time};
use tracing::info;

use crate::mesh::discovery::MeshDiscoveryConfig;

/// Slow safety read in case a membership notice is missed.
const MESH_SAFETY_READ_PERIOD: Duration = Duration::from_secs(30);

pub(crate) type MeshSeek = (bool, Option<NonZeroU32>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CountSource {
    Controller,
    Pods,
    Mesh,
    Alone,
}

impl CountSource {
    pub(crate) fn is_own(self) -> bool {
        matches!(self, Self::Pods | Self::Mesh)
    }
}

pub(crate) fn count_source(
    controller: bool,
    watch: Option<&MeshDiscoveryConfig>,
    mesh: bool,
) -> CountSource {
    if controller {
        CountSource::Controller
    } else if watch.is_some_and(MeshDiscoveryConfig::is_enabled) {
        CountSource::Pods
    } else if mesh {
        CountSource::Mesh
    } else {
        CountSource::Alone
    }
}

pub(crate) struct GatewayCount {
    by: &'static str,
    tell: Box<dyn Fn(NonZeroU32) + Send>,
    told: Cell<Option<NonZeroU32>>,
    converged: Cell<bool>,
    floored: Cell<bool>,
}

impl GatewayCount {
    pub(crate) fn new(by: &'static str, tell: impl Fn(NonZeroU32) + Send + 'static) -> Self {
        Self {
            by,
            tell: Box::new(tell),
            told: Cell::new(None),
            converged: Cell::new(false),
            floored: Cell::new(false),
        }
    }

    pub(crate) fn with_seeded(self, seeded: bool) -> Self {
        self.floored.set(seeded);
        self
    }

    pub(crate) fn counted(&self, count: NonZeroU32) {
        self.counted_by(count, self.by);
    }

    fn counted_by(&self, count: NonZeroU32, by: &str) {
        let before = self.told.replace(Some(count));
        if before == Some(count) {
            return;
        }
        let before = before.map_or_else(|| "none".to_owned(), |told| told.to_string());
        info!("The count of gateways moves from {before} to {count}, by {by}");
        (self.tell)(count);
    }

    /// Only the first count waits for a confirmed peer or a completed search.
    /// Later rounds count this gateway even while discoveries are pending.
    fn mesh_count(&self, state: &ClusterState, self_name: &str, (sought, seed): MeshSeek) {
        let state = state.read();
        let own = state.get(self_name).map(|node| node.address.as_str());
        let mut addresses = HashSet::new();
        let mut pending = false;
        for node in state.values() {
            if node.name == self_name
                || Some(node.address.as_str()) == own
                || !matches!(node.status(), NodeStatus::Alive | NodeStatus::Suspected)
            {
                continue;
            }
            if is_discovered(node) {
                pending = true;
            } else {
                addresses.insert(node.address.as_str());
            }
        }
        if self.told.get().is_none() && addresses.is_empty() && (pending || !sought) {
            return;
        }
        let others = u32::try_from(addresses.len()).unwrap_or(u32::MAX);
        drop(state);
        let live = NonZeroU32::MIN.saturating_add(others);
        let floor = seed.filter(|&n| !self.converged.get() && live < n);
        if let Some(floor) = floor {
            self.floored.set(true);
            self.counted_by(floor, "the mesh's configured peers (--mesh-peer-urls)");
        } else {
            self.converged.set(true);
            if self.floored.replace(false) {
                info!("The mesh's bootstrap gateway count seed retired (live {live})");
            }
            self.counted(live);
        }
    }
}

pub(crate) fn count_by_mesh(
    count: GatewayCount,
    state: ClusterState,
    self_name: String,
    sought: impl Fn() -> MeshSeek + Send + 'static,
    mut changes: watch::Receiver<u64>,
) -> task::JoinHandle<()> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the mesh's count runs for the lifetime of the server; shutdown aborts the handle"
    )]
    task::spawn(async move {
        let mut safety = time::interval_at(
            time::Instant::now() + MESH_SAFETY_READ_PERIOD,
            MESH_SAFETY_READ_PERIOD,
        );
        safety.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
        let mut watch_open = true;

        let _ = changes.borrow_and_update();
        count.mesh_count(&state, &self_name, sought());

        loop {
            tokio::select! {
                changed = changes.changed(), if watch_open => {
                    if changed.is_err() {
                        watch_open = false;
                        continue;
                    }
                    count.mesh_count(&state, &self_name, sought());
                    safety.reset();
                }
                _ = safety.tick() => {
                    let _ = changes.borrow_and_update();
                    count.mesh_count(&state, &self_name, sought());
                }
            }
        }
    })
}

#[cfg(test)]
#[path = "../../tests/unit/server/gateway_count/tests.rs"]
mod tests;
