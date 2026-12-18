//! Split stream values and pack batches independently of routing and message envelopes.
//! `sync_stream` composes these operations for each peer.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    LazyLock,
};

use bytes::Bytes;

use crate::service::gossip::{StreamBatch, StreamEntry};

/// A wall-clock seed in nanoseconds will usually exceed pre-restart tags. Receivers with
/// stale partials reject smaller tags. Atomic increments ignore later clock adjustments.
static STREAM_GENERATION: LazyLock<AtomicU64> = LazyLock::new(|| {
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    AtomicU64::new(seed)
});

/// Call once per published value and share its monotonic tag across all chunks. Distinct
/// tags keep concurrent publishes to the same key from mixing fragments.
pub fn next_generation() -> u64 {
    STREAM_GENERATION.fetch_add(1, Ordering::Relaxed)
}

/// Supply a monotonic tag per publish (see [`next_generation`]) and a positive `max_chunk_bytes`.
/// Values up to that limit, including empty ones, yield one entry. Larger values yield
/// `ceil(len / max_chunk_bytes)` bounded chunks in zero-based index order.
/// Tree repair pages must fit both `max_tree_repair_page_bytes` and a single chunk.
pub fn chunk_value(
    key: String,
    generation: u64,
    value: Bytes,
    max_chunk_bytes: usize,
) -> Vec<StreamEntry> {
    assert!(max_chunk_bytes > 0, "max_chunk_bytes must be non-zero");

    if value.len() <= max_chunk_bytes {
        return vec![StreamEntry {
            key,
            generation,
            chunk_index: 0,
            total_chunks: 1,
            data: value,
        }];
    }

    debug_assert!(
        !key.starts_with("tree:page:"),
        "tree:page:* values must be bounded by max_tree_repair_page_bytes \
         and never enter the multi-chunk split path"
    );

    let total_chunks = value.len().div_ceil(max_chunk_bytes);
    let mut entries = Vec::with_capacity(total_chunks);
    for index in 0..total_chunks {
        let start = index * max_chunk_bytes;
        let end = (start + max_chunk_bytes).min(value.len());
        entries.push(StreamEntry {
            key: key.clone(),
            generation,
            chunk_index: index as u32,
            total_chunks: total_chunks as u32,
            data: value.slice(start..end),
        });
    }
    entries
}

/// Use positive caps on chunk count and total payload bytes per batch. A chunk over the byte
/// cap goes alone. Dropping it would strand the other chunks because the drained buffer
/// cannot supply a retry.
pub fn build_stream_batches(
    entries: Vec<StreamEntry>,
    max_chunks_per_batch: usize,
    max_bytes_per_batch: usize,
) -> Vec<StreamBatch> {
    debug_assert!(
        max_chunks_per_batch > 0,
        "max_chunks_per_batch must be non-zero; callers should pass \
         DEFAULT_MAX_CHUNKS_PER_BATCH or another positive cap"
    );
    debug_assert!(
        max_bytes_per_batch > 0,
        "max_bytes_per_batch must be non-zero; callers should pass \
         MAX_STREAM_CHUNK_BYTES or another positive cap"
    );
    if max_chunks_per_batch == 0 || max_bytes_per_batch == 0 || entries.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut current: Vec<StreamEntry> = Vec::new();
    let mut current_bytes: usize = 0;
    for entry in entries {
        let entry_bytes = entry.data.len();
        let at_count_cap = current.len() >= max_chunks_per_batch;
        let would_exceed_bytes =
            !current.is_empty() && current_bytes.saturating_add(entry_bytes) > max_bytes_per_batch;
        if at_count_cap || would_exceed_bytes {
            out.push(StreamBatch {
                entries: std::mem::take(&mut current),
            });
            current_bytes = 0;
        }
        current_bytes = current_bytes.saturating_add(entry_bytes);
        current.push(entry);
    }
    if !current.is_empty() {
        out.push(StreamBatch { entries: current });
    }
    out
}

#[cfg(test)]
#[path = "../../tests/unit/transport/chunking/tests.rs"]
mod tests;
