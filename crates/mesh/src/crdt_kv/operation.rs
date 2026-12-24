use serde::{Deserialize, Serialize};

use super::replica::ReplicaId;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Operation {
    Insert {
        key: String,
        value: Vec<u8>,
        timestamp: u64,
        replica_id: ReplicaId,
    },
    Remove {
        key: String,
        timestamp: u64,
        replica_id: ReplicaId,
    },
}

impl Operation {
    pub fn insert(key: String, value: Vec<u8>, timestamp: u64, replica_id: ReplicaId) -> Self {
        Self::Insert {
            key,
            value,
            timestamp,
            replica_id,
        }
    }

    pub fn remove(key: String, timestamp: u64, replica_id: ReplicaId) -> Self {
        Self::Remove {
            key,
            timestamp,
            replica_id,
        }
    }

    pub fn key(&self) -> &str {
        let (Self::Insert { key, .. } | Self::Remove { key, .. }) = self;
        key
    }

    pub fn timestamp(&self) -> u64 {
        let (Self::Insert { timestamp, .. } | Self::Remove { timestamp, .. }) = self;
        *timestamp
    }

    pub fn replica_id(&self) -> ReplicaId {
        let (Self::Insert { replica_id, .. } | Self::Remove { replica_id, .. }) = self;
        *replica_id
    }
}

/// `value` matches the post-merge `get(key)`: `Some` for live bytes, `None` for a tombstone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrdtChange {
    pub key: String,
    pub value: Option<Vec<u8>>,
}

/// The operations an engine keeps for its namespace and gossips to peers; each engine decides how
/// operations with one ID, or on one key, combine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperationLog {
    operations: Vec<Operation>,
    /// Leading `operations` slice exported by `EpochMaxWins` engines.
    #[serde(skip)]
    epoch_max_wins_ops: usize,
}

impl OperationLog {
    pub(super) const AUTO_COMPACT_THRESHOLD: usize = 10_000;

    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            epoch_max_wins_ops: 0,
        }
    }

    pub(super) fn from_operations(operations: Vec<Operation>, epoch_max_wins_ops: usize) -> Self {
        Self {
            operations,
            epoch_max_wins_ops,
        }
    }

    pub(crate) fn is_epoch_max_wins(&self, index: usize) -> bool {
        index < self.epoch_max_wins_ops
    }

    pub fn append(&mut self, operation: Operation) {
        self.operations.push(operation);
    }

    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }

    /// Call only on local writes after compacting; truncating during a remote merge could stop this
    /// node relaying keys learned from peers. Returns the number dropped.
    pub(super) fn truncate_oldest_over_threshold(&mut self) -> usize {
        if self.operations.len() <= Self::AUTO_COMPACT_THRESHOLD {
            return 0;
        }
        let keep = Self::AUTO_COMPACT_THRESHOLD * 3 / 4;
        let drain_count = self.operations.len() - keep;
        self.operations.drain(..drain_count);
        drain_count
    }

    pub(super) fn retain_ops(&mut self, keep: impl FnMut(&Operation) -> bool) {
        self.operations.retain(keep);
    }

    /// Serialize to bincode bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Box<bincode::ErrorKind>> {
        bincode::serialize(self)
    }

    /// Deserialize from bincode bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Box<bincode::ErrorKind>> {
        bincode::deserialize(bytes)
    }

    pub fn len(&self) -> usize {
        self.operations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.operations.is_empty()
    }

    pub(super) fn compact_by_key<F>(&mut self, fold: F)
    where
        F: Fn(&[Operation]) -> Option<Operation>,
    {
        self.operations
            .sort_unstable_by(|a, b| a.key().cmp(b.key()));
        let mut folded: Vec<Operation> = Vec::with_capacity(self.operations.len());
        let mut start = 0;
        while start < self.operations.len() {
            let key = self.operations[start].key();
            let mut end = start + 1;
            while end < self.operations.len() && self.operations[end].key() == key {
                end += 1;
            }
            if let Some(winner) = fold(&self.operations[start..end]) {
                folded.push(winner);
            }
            start = end;
        }
        folded.sort_by_key(|op| (op.timestamp(), op.replica_id()));
        self.operations = folded;
    }
}

impl Default for OperationLog {
    fn default() -> Self {
        Self::new()
    }
}
