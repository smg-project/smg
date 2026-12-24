use std::{cmp::Reverse, collections::BTreeMap, sync::Arc, time::Duration};

use parking_lot::RwLock;
use tracing::{debug, info};

use super::{
    engine::{EngineHandle, LwwEngine, RateLimitEngine},
    merge_strategy::MergeStrategy,
    operation::{CrdtChange, Operation, OperationLog},
    replica::{LamportClock, ReplicaId},
    watermark::CrdtWatermark,
};

pub const DEFAULT_TOMBSTONE_GRACE: Duration = Duration::from_secs(300);

type EngineTable = Arc<[(String, EngineHandle)]>;

/// A replicated key-value map that hands each key to the engine of its longest matching prefix.
#[derive(Clone)]
pub struct CrdtOrMap {
    /// Keep longer prefixes first so the first match wins for both local and remote operations.
    engines: Arc<RwLock<EngineTable>>,
    default_engine: EngineHandle,
    /// All engines must share the node's Lamport clock to keep `(replica_id, timestamp)`
    /// unique. A peer routing two writes with the same ID to one LWW engine may drop one.
    clock: Arc<LamportClock>,
    replica_id: ReplicaId,
    op_snapshot: OpSnapshotCache,
}

type OpSnapshotCache = Arc<RwLock<Option<(u64, Arc<OperationLog>)>>>;

impl CrdtOrMap {
    pub fn new() -> Self {
        Self::with_replica_id(ReplicaId::new())
    }

    pub fn with_replica_id(replica_id: ReplicaId) -> Self {
        info!("Creating CRDT OR-Map, Replica ID: {}", replica_id);
        let clock = Arc::new(LamportClock::new());
        Self {
            engines: Arc::new(RwLock::new(Arc::from(Vec::new()))),
            default_engine: Arc::new(LwwEngine::new(replica_id, Arc::clone(&clock))),
            clock,
            replica_id,
            op_snapshot: Arc::new(RwLock::new(None)),
        }
    }

    /// Panics on duplicates because replacing an engine would orphan its data.
    pub(crate) fn register_merge_strategy(&self, prefix: String, strategy: MergeStrategy) {
        let engine: EngineHandle = match strategy {
            MergeStrategy::LastWriterWins => {
                Arc::new(LwwEngine::new(self.replica_id, Arc::clone(&self.clock)))
            }
            MergeStrategy::EpochMaxWins => Arc::new(RateLimitEngine::new(
                self.replica_id,
                Arc::clone(&self.clock),
            )),
        };
        let mut guard = self.engines.write();
        assert!(
            !guard.iter().any(|(p, _)| p == &prefix),
            "prefix '{prefix}' is already registered; register_merge_strategy is one-shot",
        );
        let mut next: Vec<(String, EngineHandle)> = guard.iter().cloned().collect();
        next.push((prefix, engine));
        next.sort_by_key(|(prefix, _)| Reverse(prefix.len()));
        *guard = Arc::from(next);
    }

    fn engines_snapshot(&self) -> EngineTable {
        Arc::clone(&self.engines.read())
    }

    fn engine_for_key(&self, key: &str) -> EngineHandle {
        let engines = self.engines_snapshot();
        for (prefix, engine) in engines.iter() {
            if key.starts_with(prefix.as_str()) {
                return Arc::clone(engine);
            }
        }
        Arc::clone(&self.default_engine)
    }

    fn all_engines(&self) -> Vec<EngineHandle> {
        let engines = self.engines_snapshot();
        let mut out = Vec::with_capacity(engines.len() + 1);
        for (_, engine) in engines.iter() {
            out.push(Arc::clone(engine));
        }
        out.push(Arc::clone(&self.default_engine));
        out
    }

    // Keep local writes crate-private so external callers must use CrdtNamespace::put
    // or delete. Both assert that the key matches the handle's registered prefix.
    pub(crate) fn try_insert(&self, key: String, value: Vec<u8>) -> Option<Option<Vec<u8>>> {
        let e = self.engine_for_key(&key);
        e.accepts_key(&key).then(|| e.put_local(&key, value))
    }

    pub(crate) fn try_remove(&self, key: &str) -> Option<Option<Vec<u8>>> {
        let e = self.engine_for_key(key);
        e.accepts_key(key).then(|| e.delete_local(key))
    }

    #[cfg(test)]
    pub(crate) fn insert(&self, key: String, value: Vec<u8>) -> Option<Vec<u8>> {
        self.try_insert(key, value).flatten()
    }

    #[cfg(test)]
    pub(crate) fn remove(&self, key: &str) -> Option<Vec<u8>> {
        self.try_remove(key).flatten()
    }

    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        self.engine_for_key(key).get(key)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.engine_for_key(key).contains_key(key)
    }

    /// Monotone counter for detecting state changes across all engines.
    pub fn generation(&self) -> u64 {
        self.all_engines().iter().map(|e| e.generation()).sum()
    }

    pub fn keys(&self) -> Vec<String> {
        let mut all = Vec::new();
        for engine in self.all_engines() {
            all.extend(engine.keys());
        }
        all
    }

    pub fn all(&self) -> BTreeMap<String, Vec<u8>> {
        let mut all = BTreeMap::new();
        for engine in self.all_engines() {
            for key in engine.keys() {
                if let Some(value) = engine.get(&key) {
                    all.insert(key, value);
                }
            }
        }
        all
    }

    pub fn len(&self) -> usize {
        self.all_engines().iter().map(|e| e.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn replica_id(&self) -> ReplicaId {
        self.replica_id
    }

    /// Removes metadata entries past `DEFAULT_TOMBSTONE_GRACE` in every engine; returns how many.
    pub fn gc_tombstones(&self) -> usize {
        self.gc_tombstones_with_grace(DEFAULT_TOMBSTONE_GRACE)
    }

    pub fn gc_tombstones_with_grace(&self, grace: Duration) -> usize {
        self.all_engines()
            .iter()
            .map(|e| e.gc_tombstones(grace))
            .sum()
    }

    /// Combines all engines' retained operations into one gossip log.
    pub fn get_operation_log(&self) -> OperationLog {
        let (mut ops, mut lww) = (Vec::new(), Vec::new());
        for engine in self.all_engines() {
            if engine.is_epoch_max_wins() {
                ops.extend(engine.export_ops());
            } else {
                lww.extend(engine.export_ops());
            }
        }
        let emw_ops = ops.len();
        ops.extend(lww);
        OperationLog::from_operations(ops, emw_ops)
    }

    /// A mutation between reading the generation sum and rebuilding can leave the snapshot ahead of
    /// its cache key; a later lookup then rebuilds again.
    pub fn operation_log_snapshot(&self) -> Arc<OperationLog> {
        let engines = self.engines_snapshot();
        let generation: u64 = engines
            .iter()
            .map(|(_, engine)| engine.op_generation())
            .sum::<u64>()
            + self.default_engine.op_generation();
        if let Some((cached_gen, snapshot)) = self.op_snapshot.read().as_ref() {
            if *cached_gen == generation {
                return Arc::clone(snapshot);
            }
        }
        let fresh = Arc::new(self.get_operation_log());
        *self.op_snapshot.write() = Some((generation, Arc::clone(&fresh)));
        fresh
    }

    /// Merges a peer's log into every engine and returns all resulting changes, so callers notify
    /// subscribers once for the whole merge.
    pub fn merge(&self, log: &OperationLog) -> Vec<CrdtChange> {
        self.merge_ops(log.operations()).0
    }

    pub(crate) fn merge_ops(&self, ops: &[Operation]) -> (Vec<CrdtChange>, CrdtWatermark) {
        debug!(
            "Merging {} operations into replica {}",
            ops.len(),
            self.replica_id
        );

        let engines = self.engines_snapshot();
        let default_idx = engines.len();
        let mut buckets: Vec<Vec<Operation>> = (0..=default_idx).map(|_| Vec::new()).collect();

        for op in ops {
            let idx = engines
                .iter()
                .position(|(prefix, _)| op.key().starts_with(prefix.as_str()))
                .unwrap_or(default_idx);
            let engine = engines.get(idx).map_or(&self.default_engine, |(_, e)| e);
            if !engine.accepts_key(op.key()) {
                continue;
            }
            buckets[idx].push(op.clone());
        }

        let mut ack = CrdtWatermark::new();
        let mut changes = Vec::new();
        for (idx, ops) in buckets.into_iter().enumerate() {
            if ops.is_empty() {
                continue;
            }
            ack.merge_max(&CrdtWatermark::from_ops(&ops));
            let engine = if idx == default_idx {
                Arc::clone(&self.default_engine)
            } else {
                Arc::clone(&engines[idx].1)
            };
            changes.extend(engine.apply_remote_ops(ops));
        }
        (changes, ack)
    }
}

impl Default for CrdtOrMap {
    fn default() -> Self {
        Self::new()
    }
}
