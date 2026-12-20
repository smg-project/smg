use std::{
    collections::{HashMap, HashSet},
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
    /// Writers hold the write lock from the clock tick until the op is logged, and across every
    /// `entries` change, so a relay bump never publishes a version above an op not yet logged.
    log: OpLogKeeper,
    clock: Arc<LamportClock>,
    replica_id: ReplicaId,
    generation: AtomicU64,
    gc_wire_floor: AtomicU64,
}

impl RateLimitEngine {
    pub(crate) fn new(replica_id: ReplicaId, clock: Arc<LamportClock>) -> Self {
        Self {
            entries: Arc::new(DashMap::new()),
            log: OpLogKeeper::new("RateLimitEngine"),
            clock,
            replica_id,
            generation: AtomicU64::new(0),
            gc_wire_floor: AtomicU64::new(0),
        }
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
                vacant.insert(ShardEntry {
                    state: incoming,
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

fn accept_key(key: &str) -> bool {
    if key.len() <= ratelimit::MAX_EPOCH_MAX_WINS_KEY_BYTES {
        return true;
    }
    tracing::warn!(
        key_len = key.len(),
        "RateLimitEngine rejecting oversized key"
    );
    false
}

impl NamespaceCrdtEngine for RateLimitEngine {
    fn put_local(&self, key: &str, value: Vec<u8>) -> Option<Vec<u8>> {
        if !accept_key(key) {
            return None;
        }
        let mut log = self.log.write();
        let timestamp = self.clock.tick();
        let version = RateLimitVersion::new(timestamp, self.replica_id);

        let outcome = self.merge_insert(key, &value, version);

        if outcome.changed {
            let op = Operation::insert(key.to_string(), value, timestamp, self.replica_id);
            self.log.append_locked(
                &mut log,
                op,
                || self.entries.len(),
                Self::epoch_max_wins_fold,
            );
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
        if !accept_key(key) {
            return None;
        }
        let mut log = self.log.write();
        let timestamp = self.clock.tick();
        let version = RateLimitVersion::new(timestamp, self.replica_id);
        debug!(
            "RateLimitEngine remove: key={}, timestamp={}, replica={}",
            key, timestamp, self.replica_id
        );
        let outcome = self.merge_remove(key, version);
        if outcome.changed {
            let op = Operation::remove(key.to_string(), timestamp, self.replica_id);
            self.log.append_locked(
                &mut log,
                op,
                || self.entries.len(),
                Self::epoch_max_wins_fold,
            );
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
        ops.retain(|op| accept_key(op.key()));
        if ops.is_empty() {
            return Vec::new();
        }

        // Replay every operation: a compacted snapshot can carry a `tombstone_version` absent from
        // a raw payload with the same ID.
        ops.sort_by_key(|op| (op.timestamp(), op.replica_id()));

        let mut log = self.log.write();
        let touched: HashSet<&str> = ops.iter().map(Operation::key).collect();
        let mut existing_by_key: HashMap<&str, Vec<&Operation>> = HashMap::new();
        for op in log.operations() {
            if touched.contains(op.key()) {
                existing_by_key.entry(op.key()).or_default().push(op);
            }
        }
        let prior: HashMap<String, (RateLimitState, RateLimitVersion)> = existing_by_key
            .into_iter()
            .filter_map(|(key, key_ops)| {
                ratelimit::compact_state(key_ops).map(|s| (key.to_string(), s))
            })
            .collect();

        // Advance only the wire op version when a lower-version remote op changes the canonical
        // shard or tombstone state (or recreates a key below the post-GC wire floor) so relays
        // forward past peer watermarks without altering logical point or tombstone timestamps.
        let gc_floor = self.gc_wire_floor.load(Ordering::Acquire);
        self.log.merge_batch_locked(&mut log, &ops, |key_ops| {
            let key = key_ops.first()?.key();
            let (after_state, mut wire_version) = ratelimit::compact_state(key_ops.iter())?;
            if touched.contains(key) {
                let bump_above = match prior.get(key) {
                    Some((before_state, before_ver)) => (after_state != *before_state
                        && wire_version.timestamp <= before_ver.timestamp)
                        .then_some(before_ver.timestamp),
                    None => (wire_version.timestamp < gc_floor).then(|| gc_floor.saturating_sub(1)),
                };
                if let Some(floor_ts) = bump_above {
                    let timestamp = self.clock.update(floor_ts);
                    wire_version = RateLimitVersion::new(timestamp, self.replica_id);
                }
            }
            after_state.into_operation(key.to_string(), Some(wire_version))
        });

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
                    self.merge_insert(&key, &value, version).changed
                }
                Operation::Remove {
                    key,
                    timestamp,
                    replica_id,
                } => {
                    let version = RateLimitVersion::new(timestamp, replica_id);
                    self.merge_remove(&key, version).changed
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
        if candidates.is_empty() {
            return 0;
        }

        let mut log = self.log.write();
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
            let mut next_floor = 0u64;
            for tombstone in purged.values() {
                next_floor = next_floor.max(tombstone.timestamp.saturating_add(1));
            }
            self.log.retain_locked(&mut log, |op| {
                let keep = purged
                    .get(op.key())
                    .is_none_or(|tombstone| ratelimit::op_exceeds_tombstone(op, *tombstone));
                if !keep {
                    next_floor = next_floor.max(op.timestamp().saturating_add(1));
                }
                keep
            });
            self.gc_wire_floor.fetch_max(next_floor, Ordering::AcqRel);
            if next_floor > 0 {
                self.clock.update(next_floor.saturating_sub(1));
            }
        }
        removed
    }
}
