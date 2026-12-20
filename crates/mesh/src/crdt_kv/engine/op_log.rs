use std::{
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::crdt_kv::operation::{CrdtChange, Operation, OperationLog};

pub(super) struct OpLogKeeper {
    log: RwLock<OperationLog>,
    /// Advance once under the write lock per append, remote batch or GC retain.
    generation: AtomicU64,
    engine: &'static str,
}

impl OpLogKeeper {
    pub(super) fn new(engine: &'static str) -> Self {
        Self {
            log: RwLock::new(OperationLog::new()),
            generation: AtomicU64::new(0),
            engine,
        }
    }

    /// Count all keys with metadata, including tombstones; counting only live keys can put the
    /// trigger below the compacted size and force a futile fold on every write.
    fn compact_trigger(tracked_keys: usize) -> usize {
        (tracked_keys * 2).max(64)
    }

    /// Defer the metadata count until the log exceeds the floor of `compact_trigger` (64) because
    /// `DashMap::len` scans all shards.
    pub(super) fn append(
        &self,
        op: Operation,
        tracked_keys: impl FnOnce() -> usize,
        fold: impl Fn(&[Operation]) -> Option<Operation>,
    ) {
        self.append_locked(&mut self.log.write(), op, tracked_keys, fold);
    }

    pub(super) fn append_locked(
        &self,
        log: &mut OperationLog,
        op: Operation,
        tracked_keys: impl FnOnce() -> usize,
        fold: impl Fn(&[Operation]) -> Option<Operation>,
    ) {
        log.append(op);
        self.generation.fetch_add(1, Ordering::Release);
        if log.len() > 64 && log.len() > Self::compact_trigger(tracked_keys()) {
            log.compact_by_key(fold);
            let dropped = log.truncate_oldest_over_threshold();
            if dropped > 0 {
                tracing::warn!(
                    engine = self.engine,
                    dropped,
                    total = log.len(),
                    "engine log over threshold after compaction; dropped oldest entries \
                     (out-of-spec distinct-key count)"
                );
            }
        }
    }

    /// Never truncate here (see `OperationLog::truncate_oldest_over_threshold`).
    pub(super) fn merge_batch(
        &self,
        ops: &[Operation],
        fold: impl Fn(&[Operation]) -> Option<Operation>,
    ) {
        self.merge_batch_locked(&mut self.log.write(), ops, fold);
    }

    pub(super) fn merge_batch_locked(
        &self,
        log: &mut OperationLog,
        ops: &[Operation],
        fold: impl Fn(&[Operation]) -> Option<Operation>,
    ) {
        for op in ops {
            log.append(op.clone());
        }
        log.compact_by_key(fold);
        self.generation.fetch_add(1, Ordering::Release);
    }

    pub(super) fn retain(&self, keep: impl FnMut(&Operation) -> bool) {
        self.retain_locked(&mut self.log.write(), keep);
    }

    pub(super) fn retain_locked(
        &self,
        log: &mut OperationLog,
        keep: impl FnMut(&Operation) -> bool,
    ) {
        log.retain_ops(keep);
        self.generation.fetch_add(1, Ordering::Release);
    }

    pub(super) fn write(&self) -> RwLockWriteGuard<'_, OperationLog> {
        self.log.write()
    }

    pub(super) fn read(&self) -> RwLockReadGuard<'_, OperationLog> {
        self.log.read()
    }

    pub(super) fn export(&self) -> Vec<Operation> {
        self.log.read().operations().to_vec()
    }

    pub(super) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

pub(super) fn values_before(
    ops: &[Operation],
    current: impl Fn(&str) -> Option<Vec<u8>>,
) -> HashMap<String, Option<Vec<u8>>> {
    let mut before: HashMap<String, Option<Vec<u8>>> = HashMap::new();
    for op in ops {
        if !before.contains_key(op.key()) {
            before.insert(op.key().to_string(), current(op.key()));
        }
    }
    before
}

/// An accepted newer write can leave the bytes unchanged and must then produce no [`CrdtChange`].
pub(super) fn changes(
    before: HashMap<String, Option<Vec<u8>>>,
    current: impl Fn(&str) -> Option<Vec<u8>>,
) -> Vec<CrdtChange> {
    before
        .into_iter()
        .filter_map(|(key, prior)| {
            let value = current(&key);
            (value != prior).then_some(CrdtChange { key, value })
        })
        .collect()
}
