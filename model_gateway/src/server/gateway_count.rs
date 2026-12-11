//! The count of gateways that the engine divides a `share: auto` by.

use std::{num::NonZeroU32, sync::Arc, time::Duration};

use parking_lot::Mutex;
use smg_mesh::{gossip::NodeStatus, ClusterState};
use tokio::{sync::oneshot, task, time};
use tracing::{info, warn};

/// The mesh crate's gossip round.
const MESH_READ_PERIOD: Duration = Duration::from_secs(1);

/// How long a mesh that has heard of no peer waits, from gossip's start, before
/// it answers 1: a round and a dial's connect timeout, so the first probe of a
/// join peer ends inside it; a join peer under dial backoff can miss it.
const LONE_MESH_WAIT: Duration = Duration::from_secs(6);

/// Tells the engine each new count, the larger where both answer: the mesh
/// counts lower only when its own view is broken. None before either answers.
pub(crate) struct GatewayCount {
    tell: Box<dyn Fn(NonZeroU32) + Send + Sync>,
    heard: Mutex<Heard>,
}

#[derive(Default)]
struct Heard {
    kubernetes: Option<NonZeroU32>,
    mesh: Option<NonZeroU32>,
    told: Option<NonZeroU32>,
}

impl GatewayCount {
    pub(crate) fn new(tell: impl Fn(NonZeroU32) + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self {
            tell: Box::new(tell),
            heard: Mutex::new(Heard::default()),
        })
    }

    pub(crate) fn kubernetes_counted(&self, count: NonZeroU32) {
        self.hear(|heard| heard.kubernetes = Some(count));
    }

    pub(crate) fn mesh_counted(&self, count: NonZeroU32) {
        self.hear(|heard| heard.mesh = Some(count));
    }

    fn hear(&self, write: impl FnOnce(&mut Heard)) {
        let mut heard = self.heard.lock();
        write(&mut heard);
        let (count, by) = match (heard.mesh, heard.kubernetes) {
            (Some(mesh), Some(pods)) if pods > mesh => {
                warn!(
                    "The mesh's count of gateways, {mesh}, is under the Ready pods' count, {pods}"
                );
                (pods, "Kubernetes")
            }
            (Some(count), _) => (count, "the mesh"),
            (None, Some(count)) => (count, "Kubernetes"),
            (None, None) => return,
        };
        if heard.told == Some(count) {
            return;
        }
        let before = heard.told.replace(count);
        let before = before.map_or_else(|| "none".to_owned(), |told| told.to_string());
        info!("The count of gateways moves from {before} to {count}, by {by}");
        (self.tell)(count);
    }
}

/// This gateway and each other member `Alive` or `Suspected`. `None` while no
/// other member is known and the mesh has not `waited`.
pub(crate) fn mesh_count(
    state: &ClusterState,
    self_name: &str,
    waited: bool,
) -> Option<NonZeroU32> {
    let state = state.read();
    let mut others = state
        .values()
        .filter(|node| node.name != self_name)
        .peekable();
    if !waited && others.peek().is_none() {
        return None;
    }
    let live = others.filter(|node| {
        let status = node.status;
        status == NodeStatus::Alive as i32 || status == NodeStatus::Suspected as i32
    });
    Some(NonZeroU32::MIN.saturating_add(u32::try_from(live.count()).unwrap_or(u32::MAX)))
}

pub(crate) fn count_by_mesh(
    count: Arc<GatewayCount>,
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
                count.mesh_counted(members);
            }
        }
    })
}

#[cfg(test)]
#[path = "../../tests/unit/server/gateway_count/tests.rs"]
mod tests;
