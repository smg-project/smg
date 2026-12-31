//! Compact serializable snapshot of a radix tree.
//!
//! `StringTree::snapshot` writes it; `StringTree::from_snapshot` and `StringTree::merge_snapshot`
//! read it.
//!
//! Wire format: flattened pre-order node list.  Each node stores its
//! edge label and tenant list.  Children are implicitly ordered by
//! `child_count` (parent before children in the list).

use bincode::Options as _;
use serde::{Deserialize, Serialize};

const MIN_NODE_WIRE_BYTES: usize = 20;
const MIN_TENANT_WIRE_BYTES: usize = 16;

fn read_wire_len(cursor: &mut &[u8]) -> Result<usize, Box<bincode::ErrorKind>> {
    let Some((head, rest)) = cursor.split_at_checked(8) else {
        return Err(Box::new(bincode::ErrorKind::Io(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "unexpected end of snapshot buffer",
        ))));
    };
    *cursor = rest;
    let raw = u64::from_le_bytes([
        head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
    ]);
    usize::try_from(raw).map_err(|_| Box::new(bincode::ErrorKind::SizeLimit))
}

fn validate_wire_bounds(mut cursor: &[u8]) -> Result<(), Box<bincode::ErrorKind>> {
    let node_count = read_wire_len(&mut cursor)?;
    if node_count > cursor.len() / MIN_NODE_WIRE_BYTES {
        return Err(Box::new(bincode::ErrorKind::SizeLimit));
    }
    for _ in 0..node_count {
        let edge_len = read_wire_len(&mut cursor)?;
        let Some((_, rest)) = cursor.split_at_checked(edge_len) else {
            return Err(Box::new(bincode::ErrorKind::SizeLimit));
        };
        cursor = rest;
        let tenant_count = read_wire_len(&mut cursor)?;
        if tenant_count > cursor.len() / MIN_TENANT_WIRE_BYTES {
            return Err(Box::new(bincode::ErrorKind::SizeLimit));
        }
        for _ in 0..tenant_count {
            let name_len = read_wire_len(&mut cursor)?;
            let Some((_, rest)) = cursor.split_at_checked(name_len) else {
                return Err(Box::new(bincode::ErrorKind::SizeLimit));
            };
            let Some((_, rest)) = rest.split_at_checked(8) else {
                return Err(Box::new(bincode::ErrorKind::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected end of snapshot buffer",
                ))));
            };
            cursor = rest;
        }
        let Some((_, rest)) = cursor.split_at_checked(4) else {
            return Err(Box::new(bincode::ErrorKind::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected end of snapshot buffer",
            ))));
        };
        cursor = rest;
    }
    Ok(())
}

/// Compact serializable snapshot of a radix tree.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TreeSnapshot {
    /// Flattened tree nodes in pre-order (parent before children).
    pub nodes: Vec<SnapshotNode>,
}

/// A single node in the serialized tree.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SnapshotNode {
    pub edge: String,
    /// Tenants (workers) that have this prefix cached,
    /// with their last-access epoch.
    pub tenants: Vec<(String, u64)>,
    /// Number of children (for tree reconstruction from flat list).
    pub child_count: u32,
}

impl TreeSnapshot {
    pub fn empty() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Serialize to bincode bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Box<bincode::ErrorKind>> {
        bincode::serialize(self)
    }

    /// Deserialize from bincode bytes, bounding every declared length by `bytes.len()`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Box<bincode::ErrorKind>> {
        validate_wire_bounds(bytes)?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .allow_trailing_bytes()
            .with_limit(bytes.len() as u64)
            .deserialize(bytes)
    }

    /// Number of nodes in the snapshot.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Total serialized edge bytes (approximate wire size without overhead).
    pub fn total_edge_bytes(&self) -> usize {
        self.nodes.iter().map(|n| n.edge.len()).sum()
    }
}

#[cfg(test)]
#[path = "../tests/unit/snapshot/tests.rs"]
mod tests;
