use std::fmt;

use rustc_hash::FxHashMap;
use xxhash_rust::xxh3::xxh3_64_with_seed;

pub const XXH3_SEED: u64 = 1337;

/// Position-independent XXH3-64 hash of one block's token IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct ContentHash(pub u64);

/// A block hash that includes its prefix. For the engine's `KvBlock.block_hash`, preserve
/// the bits of the signed `i64` when reading it as `u64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct SequenceHash(pub u64);

impl From<i64> for SequenceHash {
    fn from(value: i64) -> Self {
        Self(value as u64)
    }
}

impl From<u64> for SequenceHash {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

/// Internal ID for a worker URL, from [`crate::ChainIndex::worker_id`].
pub type WorkerId = u32;

/// A block from a store event, with its prefix hash and its content hash.
#[derive(Debug, Clone, Copy)]
pub struct StoredBlock {
    pub seq_hash: SequenceHash,
    pub content_hash: ContentHash,
}

/// [`crate::ChainIndex::apply_stored`] may place part of a store before returning an error.
#[derive(Debug)]
pub enum ApplyError {
    /// Worker has no entries in the index — cannot resolve parent block.
    WorkerNotTracked,
    /// `parent_seq_hash` is absent from this worker's lane map, or names a dead/recycled run (a
    /// stale twin, dropped from the lane map along with any conflicting placements of the store).
    ParentBlockNotFound,
    /// Both index and lane map keep only the `placed` leading blocks, including matches.
    ArenaCapReached { placed: usize },
}

impl fmt::Display for ApplyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorkerNotTracked => write!(f, "worker not tracked in index"),
            Self::ParentBlockNotFound => write!(f, "parent block hash not found for worker"),
            Self::ArenaCapReached { placed } => write!(
                f,
                "a run's child table or hash array would outgrow the index arena's chunk, or the \
                 arena or the run slab is at its end ({placed} leading blocks placed)"
            ),
        }
    }
}

impl std::error::Error for ApplyError {}

/// No slot for a new worker in [`crate::ChainIndex::intern_worker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerIdExhausted;

impl fmt::Display for WorkerIdExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "every worker slot of the index is taken")
    }
}

impl std::error::Error for WorkerIdExhausted {}

/// Matching prefix length in blocks by [`WorkerId`].
#[derive(Debug, Default)]
pub struct OverlapScores {
    pub scores: FxHashMap<u32, u32>,
}

/// One-shot XXH3 must match the streaming digest.
pub fn compute_content_hash(token_ids: &[u32]) -> ContentHash {
    ContentHash(hash_token_ids(token_ids, XXH3_SEED))
}

/// Each ID is hashed as four little-endian bytes.
#[inline]
pub(crate) fn hash_token_ids(token_ids: &[u32], seed: u64) -> u64 {
    if cfg!(target_endian = "little") {
        xxh3_64_with_seed(bytemuck::cast_slice(token_ids), seed)
    } else {
        hash_copied_token_ids(token_ids, seed)
    }
}

fn hash_copied_token_ids(token_ids: &[u32], seed: u64) -> u64 {
    const STACK_BYTES: usize = 1024;
    let len = token_ids.len() * 4;
    if len <= STACK_BYTES {
        return match len {
            0..=128 => hash_on_stack::<128>(token_ids, seed),
            129..=256 => hash_on_stack::<256>(token_ids, seed),
            _ => hash_on_stack::<STACK_BYTES>(token_ids, seed),
        };
    }
    let bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    xxh3_64_with_seed(&bytes, seed)
}

#[inline]
fn hash_on_stack<const N: usize>(token_ids: &[u32], seed: u64) -> u64 {
    let mut bytes = [0u8; N];
    let len = token_ids.len() * 4;
    let (slots, _) = bytes[..len].as_chunks_mut::<4>();
    for (slot, token) in slots.iter_mut().zip(token_ids) {
        *slot = token.to_le_bytes();
    }
    xxh3_64_with_seed(&bytes[..len], seed)
}

/// The prefix hash of a block: `XXH3(prev || current)` over the two hashes' little-endian bytes,
/// seeded with [`XXH3_SEED`].
///
/// To match the index, publishers must use the first content hash unchanged and chain from
/// position 1. Chaining from zero instead silently loses all prefix matches.
/// ```
/// use kv_index::{chain_prefix_hash, ContentHash, SequenceHash};
/// let contents = [ContentHash(11), ContentHash(22), ContentHash(33)];
/// let mut chain = vec![SequenceHash(contents[0].0)];
/// for &c in &contents[1..] {
///     let prev = *chain.last().unwrap();
///     chain.push(chain_prefix_hash(prev, c));
/// }
/// assert_eq!(chain.len(), 3);
/// ```
pub fn chain_prefix_hash(prev: SequenceHash, current: ContentHash) -> SequenceHash {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&prev.0.to_le_bytes());
    bytes[8..].copy_from_slice(&current.0.to_le_bytes());
    SequenceHash(xxh3_64_with_seed(&bytes, XXH3_SEED))
}

/// A partial tail is omitted because backends cache only full blocks; zero size returns no hashes.
pub fn compute_request_content_hashes(tokens: &[u32], block_size: usize) -> Vec<ContentHash> {
    if block_size == 0 {
        tracing::warn!("compute_request_content_hashes called with block_size=0, returning empty");
        return Vec::new();
    }
    tokens
        .chunks(block_size)
        .filter(|chunk| chunk.len() == block_size)
        .map(compute_content_hash)
        .collect()
}

#[cfg(test)]
#[path = "../tests/unit/block/tests.rs"]
mod tests;
