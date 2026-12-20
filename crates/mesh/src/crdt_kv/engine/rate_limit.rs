use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use dashmap::{mapref::entry::Entry as MapEntry, DashMap};
use tracing::debug;

use super::{
    op_log::{changes, OpLogKeeper},
    NamespaceCrdtEngine,
};
use crate::crdt_kv::{
    epoch_max_wins::{self as ratelimit, EpochCount, RateLimitState, RateLimitVersion},
    operation::{CrdtChange, Operation},
    replica::{LamportClock, ReplicaId},
};

struct ShardEntry {
    state: RateLimitState,
    wire_version: RateLimitVersion,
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

    fn prior_key_state(&self, key: &str) -> PriorKeyState {
        self.entries
            .get(key)
            .map(|entry| PriorKeyState {
                encoded: entry.state.encode_live(),
                value: entry.state.current_value(),
                version: Some(entry.wire_version),
            })
            .unwrap_or_default()
    }

    /// Decode under the entry lock so malformed puts serialize with valid writes to the same key.
    fn merge_insert(&self, key: &str, value: &[u8], version: RateLimitVersion) -> MergeOutcome {
        match self.entries.entry(key.to_string()) {
            MapEntry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
                let prior_live = entry.state.encode_live();
                let now_live = matches!(&entry.state, RateLimitState::Live(_));
                let Some(incoming) = ratelimit::state_from_insert_value(value, version) else {
                    return MergeOutcome {
                        changed: false,
                        prior_live,
                        new_is_live: now_live,
                    };
                };
                // Only two empty states (no live points or tombstone) can yield `None`.
                // Both inputs must have content, so treat a violation as a no-op.
                let Some(merged) = entry.state.clone().merge(incoming) else {
                    return MergeOutcome {
                        changed: false,
                        prior_live,
                        new_is_live: now_live,
                    };
                };
                let changed = merged != entry.state;
                let new_is_live = matches!(&merged, RateLimitState::Live(_));
                let next_wire = match &merged {
                    RateLimitState::Live(_) => {
                        let base = entry.wire_version.max(version);
                        merged.newest_version().map_or(base, |v| base.max(v))
                    }
                    RateLimitState::Tombstone(v) => *v,
                };
                entry.wire_version = next_wire;
                if changed {
                    update_entry(entry, merged);
                }
                MergeOutcome {
                    changed,
                    prior_live,
                    new_is_live,
                }
            }
            MapEntry::Vacant(vacant) => {
                let Some(incoming) = ratelimit::state_from_insert_value(value, version) else {
                    return MergeOutcome {
                        changed: false,
                        prior_live: None,
                        new_is_live: false,
                    };
                };
                let new_is_live = matches!(&incoming, RateLimitState::Live(_));
                let tombstoned_at = (!new_is_live).then(Instant::now);
                let wire_version = incoming
                    .newest_version()
                    .map_or(version, |v| v.max(version));
                vacant.insert(ShardEntry {
                    state: incoming,
                    wire_version,
                    tombstoned_at,
                });
                MergeOutcome {
                    changed: true,
                    prior_live: None,
                    new_is_live,
                }
            }
        }
    }

    fn merge_remove(&self, key: &str, version: RateLimitVersion) -> MergeOutcome {
        let incoming = RateLimitState::Tombstone(version);
        match self.entries.entry(key.to_string()) {
            MapEntry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
                let prior_live = entry.state.encode_live();
                let Some(merged) = entry.state.clone().merge(incoming) else {
                    return MergeOutcome {
                        changed: false,
                        prior_live,
                        new_is_live: matches!(&entry.state, RateLimitState::Live(_)),
                    };
                };
                let changed = merged != entry.state;
                let new_is_live = matches!(&merged, RateLimitState::Live(_));
                if let RateLimitState::Tombstone(v) = &merged {
                    entry.wire_version = *v;
                }
                if changed {
                    update_entry(entry, merged);
                }
                MergeOutcome {
                    changed,
                    prior_live,
                    new_is_live,
                }
            }
            MapEntry::Vacant(vacant) => {
                vacant.insert(ShardEntry {
                    state: incoming,
                    wire_version: version,
                    tombstoned_at: Some(Instant::now()),
                });
                MergeOutcome {
                    changed: true,
                    prior_live: None,
                    new_is_live: false,
                }
            }
        }
    }
}

struct MergeOutcome {
    changed: bool,
    prior_live: Option<Vec<u8>>,
    new_is_live: bool,
}

#[derive(Default)]
struct PriorKeyState {
    encoded: Option<Vec<u8>>,
    value: Option<EpochCount>,
    version: Option<RateLimitVersion>,
}

/// Give each new winning tombstone its full GC grace period. A late dominated
/// or repeated remove must not extend grace for the same winning version.
fn update_entry(entry: &mut ShardEntry, merged: RateLimitState) {
    let was_tombstone_version = tombstone_version_of(&entry.state);
    let now_tombstone_version = tombstone_version_of(&merged);
    entry.state = merged;
    match (was_tombstone_version, now_tombstone_version) {
        (None, Some(_)) => entry.tombstoned_at = Some(Instant::now()),
        (Some(_), None) => entry.tombstoned_at = None,
        (Some(was), Some(now)) if was != now => {
            entry.tombstoned_at = Some(Instant::now());
        }
        _ => {}
    }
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

        let outcome = self.merge_insert(key, &value, version);

        if outcome.changed {
            let op = Operation::insert(key.to_string(), value, timestamp, self.replica_id);
            self.append_op(op);
            self.generation.fetch_add(1, Ordering::Release);
            debug!(
                "RateLimitEngine insert: key={}, timestamp={}, replica={}",
                key, timestamp, self.replica_id
            );
        }

        match (outcome.changed, outcome.new_is_live) {
            (false, _) => outcome.prior_live,
            (true, false) => outcome.prior_live,
            (true, true) => None,
        }
    }

    fn delete_local(&self, key: &str) -> Option<Vec<u8>> {
        let timestamp = self.clock.tick();
        let version = RateLimitVersion::new(timestamp, self.replica_id);
        debug!(
            "RateLimitEngine remove: key={}, timestamp={}, replica={}",
            key, timestamp, self.replica_id
        );
        let outcome = self.merge_remove(key, version);
        if outcome.changed {
            let op = Operation::remove(key.to_string(), timestamp, self.replica_id);
            self.append_op(op);
            self.generation.fetch_add(1, Ordering::Release);
        }
        // Only Live -> Tombstone displaces a shard. A lower-version remove can
        // leave live points behind, and an existing tombstone has no live bytes.
        if outcome.changed && !outcome.new_is_live {
            outcome.prior_live
        } else {
            None
        }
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

        let mut prior: HashMap<String, PriorKeyState> = HashMap::new();
        for op in &ops {
            if !prior.contains_key(op.key()) {
                prior.insert(op.key().to_string(), self.prior_key_state(op.key()));
            }
        }

        for op in &ops {
            self.clock.update(op.timestamp());
            let version = RateLimitVersion::new(op.timestamp(), op.replica_id());
            let changed = match op {
                Operation::Insert { key, value, .. } => {
                    self.merge_insert(key, value, version).changed
                }
                Operation::Remove { key, .. } => self.merge_remove(key, version).changed,
            };
            if changed {
                self.generation.fetch_add(1, Ordering::Release);
            }
        }

        // Advance only the wire op version when a lower-version remote op changes the winning live
        // value so relays forward past peer watermarks without altering live-point timestamps.
        for (key, prev) in &prior {
            let Some(prior_ver) = prev.version else {
                continue;
            };
            let Some(mut entry) = self.entries.get_mut(key) else {
                continue;
            };
            let new_val = entry.state.current_value();
            if new_val.is_some() && new_val != prev.value && entry.wire_version <= prior_ver {
                if let Some(encoded_shard) = entry.state.encode_live() {
                    let timestamp = self.clock.update(prior_ver.timestamp);
                    entry.wire_version = RateLimitVersion::new(timestamp, self.replica_id);
                    ops.push(Operation::insert(
                        key.clone(),
                        encoded_shard,
                        timestamp,
                        self.replica_id,
                    ));
                }
            }
        }

        self.log.merge_batch(&ops, Self::epoch_max_wins_fold);

        let before = prior
            .into_iter()
            .map(|(key, prev)| (key, prev.encoded))
            .collect();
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
        let mut purged: HashMap<String, RateLimitVersion> = HashMap::new();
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
