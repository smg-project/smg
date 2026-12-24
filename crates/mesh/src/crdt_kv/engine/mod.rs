use std::{sync::Arc, time::Duration};

use super::operation::{CrdtChange, Operation};

mod lww;
mod op_log;
mod rate_limit;

pub(super) use lww::LwwEngine;
pub(super) use rate_limit::RateLimitEngine;

pub(super) trait NamespaceCrdtEngine: Send + Sync {
    fn is_epoch_max_wins(&self) -> bool {
        false
    }

    fn accepts_key(&self, _key: &str) -> bool {
        true
    }

    fn put_local(&self, key: &str, value: Vec<u8>) -> Option<Vec<u8>>;

    /// Returns prior live bytes only if the delete removed the live value, otherwise `None`.
    fn delete_local(&self, key: &str) -> Option<Vec<u8>>;

    fn get(&self, key: &str) -> Option<Vec<u8>>;
    fn contains_key(&self, key: &str) -> bool;
    fn keys(&self) -> Vec<String>;
    fn len(&self) -> usize;

    fn generation(&self) -> u64;

    /// Key log snapshots by this, not `generation`: some remote ops change only the log.
    fn op_generation(&self) -> u64;

    fn export_ops(&self) -> Vec<Operation>;

    /// Each strategy handles matching IDs and must respect tombstone boundaries in both compaction
    /// and live state.
    fn apply_remote_ops(&self, ops: Vec<Operation>) -> Vec<CrdtChange>;

    fn gc_tombstones(&self, grace: Duration) -> usize;
}

pub(super) type EngineHandle = Arc<dyn NamespaceCrdtEngine>;
