use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use dashmap::{mapref::entry::Entry as MapEntry, DashMap};
use tracing::debug;

use super::{
    op_log::{changes, values_before, OpLogKeeper},
    NamespaceCrdtEngine,
};
use crate::crdt_kv::{
    epoch_max_wins::{self as ratelimit, RateLimitState, RateLimitVersion},
    operation::{CrdtChange, Operation},
    replica::{LamportClock, ReplicaId},
};

struct ShardEntry {
    state: RateLimitState,
    tombstoned_at: Option<Instant>,
}

pub(crate) struct RateLimitEngine {
    entries: Arc<DashMap<String, ShardEntry>>,
    log: OpLogKeeper,
    clock: Arc<LamportClock>,
    replica_id: ReplicaId,
    generation: AtomicU64,
}

impl RateLimitEngine {
    pub(crate) fn new(replica_id: ReplicaId, clock: Arc<LamportClock>) -> Self {
        Self {
            entries: Arc::new(DashMap::new()),
            log: OpLogKeeper::new("RateLimitEngine"),
            clock,
            replica_id,
            generation: AtomicU64::new(0),
        }
    }

    fn append_op(&self, op: Operation) {
        self.log
            .append(op, || self.entries.len(), Self::epoch_max_wins_fold);
    }

    fn epoch_max_wins_fold(ops: &[Operation]) -> Option<Operation> {
        ratelimit::compact_operations(ops.iter())
    }

    fn current_encoded(&self, key: &str) -> Option<Vec<u8>> {
        self.entries
            .get(key)
            .and_then(|entry| entry.state.encode_live())
    }

    /// Decode under the entry lock so malformed puts serialize with valid writes to the same key.
    fn merge_insert(
        &self,
        key: &str,
        value: &[u8],
        version: RateLimitVersion,
        capture_prior: bool,
    ) -> MergeOutcome {
        let (changed, prior_state) = match self.entries.entry(key.to_string()) {
            MapEntry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
                // Only two empty states (no live points or tombstone) can yield `None`.
                // Both inputs must have content, so treat a violation as a no-op.
                match ratelimit::state_from_insert_value(value, version)
                    .and_then(|incoming| entry.state.clone().merge(incoming))
                {
                    None => (false, capture_prior.then(|| entry.state.clone())),
                    Some(merged) => {
                        let changed = merged != entry.state;
                        let new_is_live = matches!(&merged, RateLimitState::Live(_));
                        let prior = if changed {
                            let previous = update_entry(entry, merged);
                            (capture_prior && !new_is_live).then_some(previous)
                        } else {
                            capture_prior.then_some(merged)
                        };
                        (changed, prior)
                    }
                }
            }
            MapEntry::Vacant(vacant) => {
                let Some(incoming) = ratelimit::state_from_insert_value(value, version) else {
                    return MergeOutcome {
                        changed: false,
                        prior_live: None,
                    };
                };
                let new_is_live = matches!(&incoming, RateLimitState::Live(_));
                let tombstoned_at = (!new_is_live).then(Instant::now);
                vacant.insert(ShardEntry {
                    state: incoming,
                    tombstoned_at,
                });
                (true, None)
            }
        };
        MergeOutcome {
            changed,
            prior_live: prior_state.and_then(|state| encode_prior_live(&state)),
        }
    }

    fn merge_remove(
        &self,
        key: &str,
        version: RateLimitVersion,
        capture_prior: bool,
    ) -> MergeOutcome {
        let incoming = RateLimitState::Tombstone(version);
        let (changed, prior_state) = match self.entries.entry(key.to_string()) {
            MapEntry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
                match entry.state.clone().merge(incoming) {
                    None => (false, None),
                    Some(merged) => {
                        let changed = merged != entry.state;
                        let new_is_live = matches!(&merged, RateLimitState::Live(_));
                        let prior = if changed {
                            let previous = update_entry(entry, merged);
                            (capture_prior && !new_is_live).then_some(previous)
                        } else {
                            None
                        };
                        (changed, prior)
                    }
                }
            }
            MapEntry::Vacant(vacant) => {
                vacant.insert(ShardEntry {
                    state: incoming,
                    tombstoned_at: Some(Instant::now()),
                });
                (true, None)
            }
        };
        MergeOutcome {
            changed,
            prior_live: prior_state.and_then(|state| encode_prior_live(&state)),
        }
    }
}

#[cfg(test)]
thread_local! {
    static PRIOR_LIVE_ENCODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn encode_prior_live(state: &RateLimitState) -> Option<Vec<u8>> {
    let encoded = state.encode_live();
    #[cfg(test)]
    if encoded.is_some() {
        PRIOR_LIVE_ENCODES.with(|count| count.set(count.get() + 1));
    }
    encoded
}

struct MergeOutcome {
    changed: bool,
    prior_live: Option<Vec<u8>>,
}

/// Give each new winning tombstone its full GC grace period. A late dominated
/// or repeated remove must not extend grace for the same winning version.
fn update_entry(entry: &mut ShardEntry, merged: RateLimitState) -> RateLimitState {
    let was_tombstone_version = tombstone_version_of(&entry.state);
    let now_tombstone_version = tombstone_version_of(&merged);
    let previous = std::mem::replace(&mut entry.state, merged);
    match (was_tombstone_version, now_tombstone_version) {
        (None, Some(_)) => entry.tombstoned_at = Some(Instant::now()),
        (Some(_), None) => entry.tombstoned_at = None,
        (Some(was), Some(now)) if was != now => {
            entry.tombstoned_at = Some(Instant::now());
        }
        _ => {}
    }
    previous
}

fn tombstone_version_of(state: &RateLimitState) -> Option<RateLimitVersion> {
    match state {
        RateLimitState::Tombstone(version) => Some(*version),
        RateLimitState::Live(_) => None,
    }
}

impl NamespaceCrdtEngine for RateLimitEngine {
    fn put_local(&self, key: &str, value: Vec<u8>) -> Option<Vec<u8>> {
        let timestamp = self.clock.tick();
        let version = RateLimitVersion::new(timestamp, self.replica_id);

        let outcome = self.merge_insert(key, &value, version, true);

        if outcome.changed {
            let op = Operation::insert(key.to_string(), value, timestamp, self.replica_id);
            self.append_op(op);
            self.generation.fetch_add(1, Ordering::Release);
            debug!(
                "RateLimitEngine insert: key={}, timestamp={}, replica={}",
                key, timestamp, self.replica_id
            );
        }

        outcome.prior_live
    }

    fn delete_local(&self, key: &str) -> Option<Vec<u8>> {
        let timestamp = self.clock.tick();
        let version = RateLimitVersion::new(timestamp, self.replica_id);
        debug!(
            "RateLimitEngine remove: key={}, timestamp={}, replica={}",
            key, timestamp, self.replica_id
        );
        let outcome = self.merge_remove(key, version, true);
        if outcome.changed {
            let op = Operation::remove(key.to_string(), timestamp, self.replica_id);
            self.append_op(op);
            self.generation.fetch_add(1, Ordering::Release);
        }
        // Only Live -> Tombstone displaces a shard. A lower-version remove can
        // leave live points behind, and an existing tombstone has no live bytes.
        outcome.prior_live
    }

    fn get(&self, key: &str) -> Option<Vec<u8>> {
        self.current_encoded(key)
    }

    fn contains_key(&self, key: &str) -> bool {
        self.entries
            .get(key)
            .is_some_and(|entry| matches!(&entry.state, RateLimitState::Live(_)))
    }

    fn keys(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter(|entry| matches!(&entry.state, RateLimitState::Live(_)))
            .map(|entry| entry.key().clone())
            .collect()
    }

    fn len(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| matches!(&entry.state, RateLimitState::Live(_)))
            .count()
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn op_generation(&self) -> u64 {
        self.log.generation()
    }

    fn export_ops(&self) -> Vec<Operation> {
        self.log.export()
    }

    fn apply_remote_ops(&self, mut ops: Vec<Operation>) -> Vec<CrdtChange> {
        if ops.is_empty() {
            return Vec::new();
        }

        // Replay every operation: a compacted snapshot can carry a `tombstone_version` absent from
        // a raw payload with the same ID.
        ops.sort_by_key(|op| (op.timestamp(), op.replica_id()));

        self.log.merge_batch(&ops, Self::epoch_max_wins_fold);

        let before = values_before(&ops, |key| self.current_encoded(key));

        for op in ops {
            self.clock.update(op.timestamp());
            let changed = match op {
                Operation::Insert {
                    key,
                    value,
                    timestamp,
                    replica_id,
                } => {
                    let version = RateLimitVersion::new(timestamp, replica_id);
                    self.merge_insert(&key, &value, version, false).changed
                }
                Operation::Remove {
                    key,
                    timestamp,
                    replica_id,
                } => {
                    let version = RateLimitVersion::new(timestamp, replica_id);
                    self.merge_remove(&key, version, false).changed
                }
            };
            if changed {
                self.generation.fetch_add(1, Ordering::Release);
            }
        }

        changes(before, |key| self.current_encoded(key))
    }

    fn gc_tombstones(&self, grace: Duration) -> usize {
        let now = Instant::now();
        let candidates: Vec<String> = self
            .entries
            .iter()
            .filter(|entry| {
                matches!(&entry.state, RateLimitState::Tombstone(_))
                    && entry
                        .tombstoned_at
                        .is_some_and(|at| now.saturating_duration_since(at) >= grace)
            })
            .map(|entry| entry.key().clone())
            .collect();

        let mut removed = 0;
        let mut purged: std::collections::HashMap<String, RateLimitVersion> =
            std::collections::HashMap::new();
        for key in candidates {
            let was_removed = self.entries.remove_if(&key, |_, entry| {
                matches!(&entry.state, RateLimitState::Tombstone(_))
                    && entry
                        .tombstoned_at
                        .is_some_and(|at| now.saturating_duration_since(at) >= grace)
            });
            if let Some((key, entry)) = was_removed {
                removed += 1;
                if let RateLimitState::Tombstone(version) = entry.state {
                    purged.insert(key, version);
                }
            }
        }
        if !purged.is_empty() {
            self.log.retain(|op| {
                purged.get(op.key()).is_none_or(|tombstone| {
                    RateLimitVersion::new(op.timestamp(), op.replica_id()) > *tombstone
                })
            });
        }
        removed
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/crdt_kv/engine/rate_limit/tests.rs"]
mod tests;
