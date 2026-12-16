//! Each engine owns its namespace's state, metadata, locks and log.
//! See `CrdtOrMap::clock` for the shared clock requirement.

use std::{sync::Arc, time::Duration};

use super::operation::{CrdtChange, Operation};

mod lww;
mod op_log;
mod rate_limit;

pub(super) use lww::LwwEngine;
pub(super) use rate_limit::RateLimitEngine;

/// Values cross this boundary as bytes so the router need not know each strategy's
/// internal types or merge rules.
pub(super) trait NamespaceCrdtEngine: Send + Sync {
    /// Returns displaced live bytes on acceptance or current live bytes on rejection,
    /// if present. Returns `None` if there is no well-defined previous value, including
    /// an accepted EpochMaxWins update that leaves the shard live.
    fn put_local(&self, key: &str, value: Vec<u8>) -> Option<Vec<u8>>;

    /// Returns prior live bytes only if the delete removed the live value, otherwise `None`.
    fn delete_local(&self, key: &str) -> Option<Vec<u8>>;

    fn get(&self, key: &str) -> Option<Vec<u8>>;
    fn contains_key(&self, key: &str) -> bool;
    fn keys(&self) -> Vec<String>;
    fn len(&self) -> usize;

    /// Monotone counter that advances on every accepted local or remote change to live state.
    fn generation(&self) -> u64;

    /// Use this monotone counter to invalidate log snapshots. Even a losing remote
    /// operation appended for relay can change the log without changing live state.
    fn op_generation(&self) -> u64;

    /// Export all retained operations in deterministic order.
    fn export_ops(&self) -> Vec<Operation>;

    /// Compact the merged log before replay. Each strategy handles matching IDs
    /// and must respect tombstone boundaries in both compaction and live state.
    /// Ownership lets the engine move operations during replay without cloning them.
    /// Report observable changes as defined by [`CrdtChange`].
    fn apply_remote_ops(&self, ops: Vec<Operation>) -> Vec<CrdtChange>;

    /// Count metadata entries removed for tombstones aged at least `grace`. Purge log entries
    /// up to each collected tombstone's version to stop gossiping dead keys and keep
    /// log size in step with the compaction trigger. Preserve newer writes to reused keys.
    fn gc_tombstones(&self, grace: Duration) -> usize;
}

pub(super) type EngineHandle = Arc<dyn NamespaceCrdtEngine>;
