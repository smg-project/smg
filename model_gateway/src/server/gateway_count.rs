//! The count of gateways that the engine divides a `share: auto` by.

use std::{cell::Cell, collections::HashSet, num::NonZeroU32, time::Duration};

use smg_mesh::{gossip::NodeStatus, is_discovered, ClusterState};
use tokio::{task, time};
use tracing::info;

use crate::mesh::discovery::MeshDiscoveryConfig;

/// The mesh crate's gossip round.
const MESH_READ_PERIOD: Duration = Duration::from_secs(1);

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
}

/// This gateway and one per other address a member's own word holds `Alive`
/// or `Suspected`: a gateway that restarts on its socket under a new name is
/// one gateway, and a discovery's entry for a pod counts once the member's
/// word replaces it. `None` while the only live others are a discovery's, or
/// none is live and the mesh has not `sought` its peers.
pub(crate) fn mesh_count(
    state: &ClusterState,
    self_name: &str,
    sought: bool,
) -> Option<NonZeroU32> {
    let state = state.read();
    let own = state.get(self_name).map(|node| node.address.as_str());
    let live: Vec<_> = state
        .values()
        .filter(|node| node.name != self_name && Some(node.address.as_str()) != own)
        .filter(|node| {
            let status = node.status;
            status == NodeStatus::Alive as i32 || status == NodeStatus::Suspected as i32
        })
        .collect();
    let words = live.iter().filter(|node| !is_discovered(node));
    let addresses: HashSet<&str> = words.map(|node| node.address.as_str()).collect();
    if addresses.is_empty() && (!live.is_empty() || !sought) {
        return None;
    }
    Some(NonZeroU32::MIN.saturating_add(u32::try_from(addresses.len()).unwrap_or(u32::MAX)))
}

pub(crate) fn count_by_mesh(
    count: GatewayCount,
    state: ClusterState,
    self_name: String,
    sought: impl Fn() -> bool + Send + 'static,
) -> task::JoinHandle<()> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the mesh's count runs for the lifetime of the server; shutdown aborts the handle"
    )]
    task::spawn(async move {
        // The mesh crate offers no notice of a membership change.
        let mut rounds = time::interval(MESH_READ_PERIOD);
        loop {
            rounds.tick().await;
            if let Some(members) = mesh_count(&state, &self_name, sought()) {
                count.counted(members);
            }
        }
    })
}

#[cfg(test)]
#[path = "../../tests/unit/server/gateway_count/tests.rs"]
mod tests;
