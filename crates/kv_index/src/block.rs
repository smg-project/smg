//! Blocks and their hashes: the vocabulary every index in this crate shares.
//!
//! An engine names a cached block by a position-aware hash (its chain hash,
//! [`SequenceHash`]) and publishes the block's token ids; the router hashes
//! the tokens into a position-independent [`ContentHash`] (XXH3) and chains
//! content hashes into its own prefix hashes ([`chain_prefix_hash`]). A
//! request is the sequence of content hashes of its full blocks
//! ([`compute_request_content_hashes`]); an index scores each worker with the
//! length of the request prefix it holds ([`OverlapScores`]).

use std::fmt;

use rustc_hash::FxHashMap;
use xxhash_rust::xxh3::xxh3_64_with_seed;

/// Seed for XXH3 hashing.
pub const XXH3_SEED: u64 = 1337;

/// Position-independent content hash of tokens within a single block.
/// Computed via XXH3-64 from token IDs. Same tokens always produce the same hash
/// regardless of their position in the sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct ContentHash(pub u64);

/// Position-aware block hash from backend (sequence hash).
/// Matches the `block_hash` field in KvBlock proto (i64, bitwise reinterpreted as u64).
/// Different from ContentHash because it encodes the full prefix history.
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

/// Internal worker identifier used in [`OverlapScores`].
///
/// Consumers map worker URLs to this type via [`ChainIndex::worker_id`](crate::ChainIndex::worker_id).
pub type WorkerId = u32;

/// A block from a store event, carrying both hash representations.
#[derive(Debug, Clone, Copy)]
pub struct StoredBlock {
    /// Position-aware hash from the backend proto (`block_hash` field).
    pub seq_hash: SequenceHash,
    /// Position-independent hash computed from token IDs via XXH3.
    pub content_hash: ContentHash,
}

/// Error returned by [`ChainIndex::apply_stored`](crate::ChainIndex::apply_stored) when the event cannot be applied.
#[derive(Debug)]
pub enum ApplyError {
    /// Worker has no entries in the index — cannot resolve parent block.
    WorkerNotTracked,
    /// The specified `parent_seq_hash` was not found in this worker's reverse lookup.
    ParentBlockNotFound,
    /// A run's child table or hash array would outgrow an arena chunk (the fan-out and run-length
    /// caps), or the arena or the run slab is at its end: the store is declined from the block that
    /// would pass the cap and counted. Its `placed` leading blocks were placed as any store's (a
    /// worker that matched a run at the cap is a holder of what it matched, in the index and in its
    /// lane map); the rest are in neither.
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

/// Error returned by [`ChainIndex::intern_worker`](crate::ChainIndex::intern_worker) when every
/// worker slot of the index is taken (`max_workers`, 1,024 per model in the gateway). Ids are
/// handed back when a worker is removed, so this bounds the workers interned at once, not the
/// churn over the index's lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerIdExhausted;

impl fmt::Display for WorkerIdExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "every worker slot of the index is taken")
    }
}

impl std::error::Error for WorkerIdExhausted {}

/// Overlap scores: how many consecutive blocks each worker has cached.
///
/// Keys are internal `u32` worker IDs. Use [`ChainIndex::worker_id`](crate::ChainIndex::worker_id) to
/// map a worker URL to its internal ID for lookups. A worker's total block count
/// is available separately through [`ChainIndex::worker_block_count`](crate::ChainIndex::worker_block_count); it
/// is not collected per lookup, since no routing decision reads it there.
#[derive(Debug, Default)]
pub struct OverlapScores {
    /// internal_worker_id → number of matching prefix blocks (depth in indexer)
    pub scores: FxHashMap<u32, u32>,
}

/// One shot over the block's bytes: the streaming hasher derives a seeded
/// secret per instance before it sees a byte, which outweighs hashing a
/// 16-token block. Same digest either way (the test below pins that).
pub fn compute_content_hash(token_ids: &[u32]) -> ContentHash {
    ContentHash(hash_token_ids(token_ids, XXH3_SEED))
}

/// XXH3 under `seed` over a block's token ids, each as four little-endian
/// bytes.
///
/// On a little-endian target the ids' own bytes are those bytes, so the
/// block is hashed where it lies. A copy onto the stack costs more than its
/// instructions: the hash reads the buffer back at once, and that read waits
/// for the copy's store at some stack depths of the caller. Another target
/// has to copy the ids out first ([`hash_copied_token_ids`]).
#[inline]
pub(crate) fn hash_token_ids(token_ids: &[u32], seed: u64) -> u64 {
    if cfg!(target_endian = "little") {
        xxh3_64_with_seed(bytemuck::cast_slice(token_ids), seed)
    } else {
        hash_copied_token_ids(token_ids, seed)
    }
}

/// [`hash_token_ids`] where an id's own bytes are not little-endian: one
/// shot over a copy of the ids' little-endian bytes, on the stack for a
/// block of up to 256 tokens. The buffer is the smallest of three sizes that
/// holds the block: zeroing one sized for 256 tokens costs as much as
/// hashing a 16-token block.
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

/// [`hash_copied_token_ids`] over a zeroed stack buffer of `N` bytes, which
/// holds the block.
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

/// Rolling prefix hash over content hashes: `XXH3(prev || current)`, the
/// same chaining the chain index computes internally. Exported so
/// out-of-process publishers (the radix index service's placement feed)
/// can synthesize byte-identical position chains for identical prefixes.
///
/// Note the base case: position 0's `SequenceHash` is the bare
/// `ContentHash` value (`SequenceHash(c0.0)`), NOT
/// `chain_prefix_hash(SequenceHash(0), c0)`. Callers must seed with the
/// first content hash and chain from position 1, or the whole chain
/// silently diverges from the indexer's (zero prefix matches, no error):
///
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

/// Chunk request tokens by block size and compute a [`ContentHash`] per full block.
///
/// This is the entry point for the **query path**: given a request's token IDs and
/// the backend's block size, produce the content-hash sequence that
/// [`ChainIndex::find_matches`](crate::ChainIndex::find_matches) expects.
///
/// Partial trailing chunks (fewer tokens than `block_size`) are discarded because
/// backends only cache full blocks.
///
/// Returns an empty `Vec` if `block_size` is 0.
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
