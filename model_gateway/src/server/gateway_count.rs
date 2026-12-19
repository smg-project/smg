//! The count of gateways that the engine divides a `share: auto` by.

use std::{cell::Cell, collections::HashSet, num::NonZeroU32, time::Duration};

use smg_mesh::{gossip::NodeStatus, is_discovered, ClusterState};
use tokio::{sync::watch, task, time};
use tracing::info;

use crate::mesh::discovery::MeshDiscoveryConfig;

/// Slow safety read in case a membership notice is missed.
const MESH_SAFETY_READ_PERIOD: Duration = Duration::from_secs(30);

/// Who states this gateway's count of gateways to its engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CountSource {
    /// The controller at the gateway's address, for the specs it pushes.
    Controller,
    /// The watch of router pods: the Ready pods under its selector.
    Pods,
    /// The mesh: its live members, one per address.
    Mesh,
    /// No one: the gateway is one host alone.
    Alone,
}

impl CountSource {
    /// Whether the gateway itself counts: by its watch or by its mesh.
    pub(crate) fn is_own(self) -> bool {
        matches!(self, Self::Pods | Self::Mesh)
    }
}

/// The one source of the count, from whether a controller's address is set,
/// the watch of router pods the gateway would run, and whether a mesh runs.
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

/// Tells the engine each new count of one source, `by`; none before its first.
pub(crate) struct GatewayCount {
    by: &'static str,
    tell: Box<dyn Fn(NonZeroU32) + Send>,
    told: Cell<Option<NonZeroU32>>,
}

impl GatewayCount {
    pub(crate) fn new(by: &'static str, tell: impl Fn(NonZeroU32) + Send + 'static) -> Self {
        Self {
            by,
            tell: Box::new(tell),
            told: Cell::new(None),
        }
    }

    pub(crate) fn counted(&self, count: NonZeroU32) {
        let before = self.told.replace(Some(count));
        if before == Some(count) {
            return;
        }
        let before = before.map_or_else(|| "none".to_owned(), |told| told.to_string());
        info!(
            "The count of gateways moves from {before} to {count}, by {}",
            self.by
        );
        (self.tell)(count);
    }

    /// Only the first count waits for a confirmed peer or a completed search.
    /// Later rounds count this gateway even while discoveries are pending.
    fn mesh_count(&self, state: &ClusterState, self_name: &str, sought: bool) {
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
        self.counted(NonZeroU32::MIN.saturating_add(others));
    }
}

pub(crate) fn count_by_mesh(
    count: GatewayCount,
    state: ClusterState,
    self_name: String,
    sought: impl Fn() -> bool + Send + 'static,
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
