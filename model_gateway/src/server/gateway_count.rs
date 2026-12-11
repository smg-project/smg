//! The count of gateways that the engine divides a `share: auto` by.

use std::{cell::Cell, collections::HashSet, num::NonZeroU32, time::Duration};

use smg_mesh::{gossip::NodeStatus, ClusterState};
use tokio::{sync::oneshot, task, time};
use tracing::info;

use crate::mesh::discovery::MeshDiscoveryConfig;

/// The mesh crate's gossip round.
const MESH_READ_PERIOD: Duration = Duration::from_secs(1);

/// How long a mesh that has heard of no peer waits, from gossip's start, before
/// it answers 1: a round and a dial's connect timeout, so the first probe of a
/// join peer ends inside it; a join peer under dial backoff can miss it.
const LONE_MESH_WAIT: Duration = Duration::from_secs(6);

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

/// This gateway and one per other address `Alive` or `Suspected`: a gateway
/// that restarts on its socket under a new name is one gateway. `None` while
/// no other member is known and the mesh has not `waited`.
pub(crate) fn mesh_count(
    state: &ClusterState,
    self_name: &str,
    waited: bool,
) -> Option<NonZeroU32> {
    let state = state.read();
    let own = state.get(self_name).map(|node| node.address.as_str());
    let mut others = state
        .values()
        .filter(|node| node.name != self_name && Some(node.address.as_str()) != own)
        .peekable();
    if !waited && others.peek().is_none() {
        return None;
    }
    let live = others.filter(|node| {
        let status = node.status;
        status == NodeStatus::Alive as i32 || status == NodeStatus::Suspected as i32
    });
    let addresses: HashSet<&str> = live.map(|node| node.address.as_str()).collect();
    Some(NonZeroU32::MIN.saturating_add(u32::try_from(addresses.len()).unwrap_or(u32::MAX)))
}

pub(crate) fn count_by_mesh(
    count: GatewayCount,
    state: ClusterState,
    self_name: String,
    gossip_started: oneshot::Receiver<()>,
) -> task::JoinHandle<()> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the mesh's count runs for the lifetime of the server; shutdown aborts the handle"
    )]
    task::spawn(async move {
        let _ = gossip_started.await;
        let started = time::Instant::now();
        // The mesh crate offers no notice of a membership change.
        let mut rounds = time::interval(MESH_READ_PERIOD);
        loop {
            rounds.tick().await;
            let waited = started.elapsed() >= LONE_MESH_WAIT;
            if let Some(members) = mesh_count(&state, &self_name, waited) {
                count.counted(members);
            }
        }
    })
}

#[cfg(test)]
#[path = "../../tests/unit/server/gateway_count/tests.rs"]
mod tests;
