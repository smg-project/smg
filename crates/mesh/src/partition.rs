use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::RwLock;
use tracing::warn;

use super::service::gossip::{NodeState, NodeStatus};

/// Settings for partition detection: how long a node may go unseen before it counts as
/// unreachable, and how many reachable nodes make a quorum.
#[derive(Debug, Clone)]
pub struct PartitionConfig {
    pub unreachable_timeout: Duration,
    pub min_cluster_size: usize,
    pub quorum_threshold: usize,
}

impl Default for PartitionConfig {
    fn default() -> Self {
        Self {
            unreachable_timeout: Duration::from_secs(30),
            min_cluster_size: 3,
            quorum_threshold: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartitionState {
    Normal,
    PartitionedWithQuorum,
    PartitionedWithoutQuorum,
}

#[derive(Debug)]
pub struct PartitionDetector {
    config: PartitionConfig,
    last_seen: Arc<RwLock<BTreeMap<String, Instant>>>,
    current_state: Arc<RwLock<PartitionState>>,
}

impl PartitionDetector {
    pub fn new(config: PartitionConfig) -> Self {
        Self {
            config,
            last_seen: Arc::new(RwLock::new(BTreeMap::new())),
            current_state: Arc::new(RwLock::new(PartitionState::Normal)),
        }
    }

    /// Update last seen time for a node.
    pub fn update_last_seen(&self, node_name: &str) {
        let mut last_seen = self.last_seen.write();
        Self::record_last_seen(&mut last_seen, node_name, Instant::now());
    }

    #[cfg(test)]
    fn update_last_seen_at(&self, node_name: &str, now: Instant) {
        let mut last_seen = self.last_seen.write();
        Self::record_last_seen(&mut last_seen, node_name, now);
    }

    fn record_last_seen(last_seen: &mut BTreeMap<String, Instant>, node_name: &str, now: Instant) {
        last_seen
            .entry(node_name.to_string())
            .and_modify(|seen| *seen = (*seen).max(now))
            .or_insert(now);
    }

    /// Classify the partition from the `Alive` nodes of `cluster_state` and when each was last
    /// seen, and keep the result as the current state.
    pub fn detect_partition(&self, cluster_state: &BTreeMap<String, NodeState>) -> PartitionState {
        self.detect_partition_at(cluster_state, Instant::now())
    }

    fn detect_partition_at(
        &self,
        cluster_state: &BTreeMap<String, NodeState>,
        now: Instant,
    ) -> PartitionState {
        let last_seen = self.last_seen.read();

        let mut alive_count = 0;
        let mut reachable_count = 0;
        let mut unreachable_count = 0;

        for (name, node) in cluster_state {
            if node.status == NodeStatus::Alive as i32 {
                alive_count += 1;
                match self.unreachable_for(&last_seen, name, now) {
                    None => reachable_count += 1,
                    Some(unseen) => {
                        unreachable_count += 1;
                        warn!("Node {} unreachable for {:?}", name, unseen);
                    }
                }
            }
        }

        let state = if unreachable_count == 0 {
            PartitionState::Normal
        } else if reachable_count >= self.config.quorum_threshold {
            PartitionState::PartitionedWithQuorum
        } else {
            PartitionState::PartitionedWithoutQuorum
        };

        *self.current_state.write() = state.clone();

        if state != PartitionState::Normal {
            warn!(
                "Partition detected: state={:?}, reachable={}, unreachable={}, total_alive={}",
                state, reachable_count, unreachable_count, alive_count
            );
        }

        state
    }

    pub fn current_state(&self) -> PartitionState {
        self.current_state.read().clone()
    }

    /// Whether `reachable_count` reaches the configured quorum threshold.
    pub fn has_quorum(&self, reachable_count: usize) -> bool {
        reachable_count >= self.config.quorum_threshold
    }

    pub fn get_unreachable_nodes(
        &self,
        cluster_state: &BTreeMap<String, NodeState>,
    ) -> Vec<String> {
        self.get_unreachable_nodes_at(cluster_state, Instant::now())
    }

    fn get_unreachable_nodes_at(
        &self,
        cluster_state: &BTreeMap<String, NodeState>,
        now: Instant,
    ) -> Vec<String> {
        let last_seen = self.last_seen.read();
        cluster_state
            .iter()
            .filter(|(name, node)| {
                node.status == NodeStatus::Alive as i32
                    && self.unreachable_for(&last_seen, name, now).is_some()
            })
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// `None` while the node is reachable: seen within the timeout or not seen yet (a new node).
    fn unreachable_for(
        &self,
        last_seen: &BTreeMap<String, Instant>,
        name: &str,
        now: Instant,
    ) -> Option<Duration> {
        let unseen = now.duration_since(*last_seen.get(name)?);
        (unseen >= self.config.unreachable_timeout).then_some(unseen)
    }

    /// Whether the last detected state is normal or partitioned with a quorum.
    pub fn should_serve(&self) -> bool {
        let state = self.current_state.read();
        matches!(
            *state,
            PartitionState::Normal | PartitionState::PartitionedWithQuorum
        )
    }
}

impl Default for PartitionDetector {
    fn default() -> Self {
        Self::new(PartitionConfig::default())
    }
}

#[cfg(test)]
#[path = "../tests/unit/partition/tests.rs"]
mod tests;
