use std::collections::HashMap;

use super::{operation::Operation, replica::ReplicaId};

pub type CrdtVersion = (u64, ReplicaId);

/// Tracks one peer's acknowledged versions per key, ordered by `(Lamport timestamp, replica_id)` so
/// a new winner at the same timestamp still gets sent. Per key, because a higher version acked on
/// another key must not mask a dropped write on this one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CrdtWatermark {
    versions: HashMap<String, CrdtVersion>,
}

impl CrdtWatermark {
    /// Empty watermark — every op is allowed (a fresh peer gets the full set).
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a receiver's acknowledgment from the highest supplied version per key.
    pub fn from_ops(ops: &[Operation]) -> Self {
        let mut versions: HashMap<String, CrdtVersion> = HashMap::new();
        for op in ops {
            let id = (op.timestamp(), op.replica_id());
            match versions.get_mut(op.key()) {
                Some(existing) => *existing = (*existing).max(id),
                None => {
                    versions.insert(op.key().to_owned(), id);
                }
            }
        }
        Self { versions }
    }

    /// True for a key not yet acknowledged or a write newer than the key's acknowledged version.
    pub fn allows(&self, op: &Operation) -> bool {
        match self.get(op.key()) {
            Some(acked) => (op.timestamp(), op.replica_id()) > acked,
            None => true,
        }
    }

    pub fn get(&self, key: &str) -> Option<CrdtVersion> {
        self.versions.get(key).copied()
    }

    /// Keeps the higher acknowledged version of each key, so a duplicate or out-of-order
    /// acknowledgment never moves the watermark backwards.
    pub fn merge_max(&mut self, other: &CrdtWatermark) {
        for (key, &id) in &other.versions {
            match self.versions.get_mut(key) {
                Some(existing) => *existing = (*existing).max(id),
                None => {
                    self.versions.insert(key.clone(), id);
                }
            }
        }
    }

    /// Like [`Self::merge_max`], but consumes received pairs without cloning keys or building a
    /// temporary map.
    pub fn merge_max_owned<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = (String, CrdtVersion)>,
    {
        for (key, id) in iter {
            match self.versions.get_mut(&key) {
                Some(existing) => *existing = (*existing).max(id),
                None => {
                    self.versions.insert(key, id);
                }
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, CrdtVersion)> {
        self.versions.iter().map(|(k, &id)| (k.as_str(), id))
    }

    pub fn is_empty(&self) -> bool {
        self.versions.is_empty()
    }
}

impl FromIterator<(String, CrdtVersion)> for CrdtWatermark {
    fn from_iter<I: IntoIterator<Item = (String, CrdtVersion)>>(iter: I) -> Self {
        let mut watermark = Self::new();
        watermark.merge_max_owned(iter);
        watermark
    }
}

#[cfg(test)]
#[path = "../../tests/unit/crdt_kv/watermark/tests.rs"]
mod tests;
