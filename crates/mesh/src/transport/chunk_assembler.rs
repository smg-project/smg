//! Reassemble oversized values for the at-most-once stream path.
//!
//! The assembler has no retries or watermarks. After a lost chunk, the application must
//! regenerate the value on retry. Gossip GC expires partials at least 30 s old.

use std::{
    cmp::Ordering,
    mem::size_of,
    time::{Duration, Instant},
};

use bytes::Bytes;
use dashmap::DashMap;

/// Bound partials across all peers even if a sender keeps using new keys.
pub const DEFAULT_MAX_CONCURRENT_ASSEMBLIES: usize = 20;

/// Receiver budget across partial assemblies, independent of sender payload limits.
pub const DEFAULT_MAX_ASSEMBLER_BYTES: usize = 512 * 1024 * 1024;

/// Check the advertised count before allocating slots. Otherwise a single header could
/// allocate gigabytes before the byte cap applies.
pub const MAX_TOTAL_CHUNKS: u32 = 1024;

/// `(peer_id, key)` keeps one peer's generation reset from discarding another's partial.
type AssemblyKey = (String, String);

pub struct ChunkAssembler {
    assemblies: DashMap<AssemblyKey, AssemblyState>,
    max_concurrent: usize,
    max_bytes: usize,
}

struct AssemblyState {
    generation: u64,
    received_count: u32,
    /// Maintained on fill so `bytes_held` never has to scan the slots.
    payload_bytes: usize,
    chunks: Vec<Option<Bytes>>,
    created_at: Instant,
}

#[cfg(test)]
thread_local! {
    /// Slots whose payload length was read on this thread, for the tests
    /// that count them.
    static SLOT_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn slot_len(slot: Option<&Bytes>) -> usize {
    #[cfg(test)]
    SLOT_READS.set(SLOT_READS.get() + 1);
    slot.map_or(0, Bytes::len)
}

impl AssemblyState {
    fn new(generation: u64, total: u32) -> Self {
        let n = total as usize;
        Self {
            generation,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None; n],
            created_at: Instant::now(),
        }
    }

    /// A duplicate index replaces its payload without double-counting the slot or its bytes.
    fn fill(&mut self, index: usize, data: Bytes) {
        let slot = &mut self.chunks[index];
        if slot.is_none() {
            self.received_count += 1;
        }
        self.payload_bytes = self.payload_bytes - slot_len(slot.as_ref()) + data.len();
        *slot = Some(data);
    }

    fn is_complete(&self) -> bool {
        self.received_count as usize == self.chunks.len()
    }

    /// The byte cap includes the vector's slot overhead, even for empty slots.
    fn bytes_held(&self) -> usize {
        let overhead = self.chunks.len() * size_of::<Option<Bytes>>();
        self.payload_bytes + overhead
    }

    /// Keep each `Bytes` allocation to avoid doubling peak payload memory on completion.
    fn assemble(self) -> Vec<Bytes> {
        self.chunks.into_iter().flatten().collect()
    }
}

impl ChunkAssembler {
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_MAX_CONCURRENT_ASSEMBLIES,
            DEFAULT_MAX_ASSEMBLER_BYTES,
        )
    }

    pub fn with_limits(max_concurrent: usize, max_bytes: usize) -> Self {
        Self {
            assemblies: DashMap::new(),
            max_concurrent,
            max_bytes,
        }
    }

    /// Return fragments only if the generation is still complete when removed, otherwise `None`.
    /// For an existing `(peer_id, key)`, replace the assembly on a newer generation and ignore
    /// older ones. Chunks in the same generation must agree on `total`. Silently drop chunks
    /// with `total` outside `1..=MAX_TOTAL_CHUNKS` or `index >= total`.
    pub fn receive_chunk(
        &self,
        peer_id: &str,
        key: &str,
        generation: u64,
        index: u32,
        total: u32,
        data: Bytes,
    ) -> Option<Vec<Bytes>> {
        if total == 0 || total > MAX_TOTAL_CHUNKS || index >= total {
            return None;
        }

        let asm_key: AssemblyKey = (peer_id.to_string(), key.to_string());

        // Record under the shard lock, then build the fragment vector outside the guard.
        let completed = {
            let mut entry = self
                .assemblies
                .entry(asm_key.clone())
                .or_insert_with(|| AssemblyState::new(generation, total));

            match generation.cmp(&entry.generation) {
                Ordering::Greater => {
                    *entry = AssemblyState::new(generation, total);
                }
                Ordering::Less => {
                    return None;
                }
                Ordering::Equal => {
                    if entry.chunks.len() != total as usize {
                        return None;
                    }
                }
            }

            entry.fill(index as usize, data);

            entry.is_complete()
        };

        if !completed {
            self.enforce_bounds();
            return None;
        }

        // Recheck atomically. A newer generation may have replaced ours since the lock dropped.
        self.assemblies
            .remove_if(&asm_key, |_, state| {
                state.generation == generation && state.is_complete()
            })
            .map(|(_, state)| state.assemble())
    }

    /// After a fill that leaves a partial, evict the oldest by creation time for the count cap
    /// and the largest by bytes for the byte cap. Exclude complete entries from the checks and
    /// evictions here while `receive_chunk` takes them.
    fn enforce_bounds(&self) {
        while self.incomplete_count() > self.max_concurrent {
            let Some((k, gen)) = self.oldest_incomplete() else {
                break;
            };
            self.try_evict_stale(&k, gen);
        }
        while self.incomplete_bytes() > self.max_bytes {
            let Some((k, gen)) = self.largest_incomplete() else {
                break;
            };
            self.try_evict_stale(&k, gen);
        }
    }

    fn incomplete_count(&self) -> usize {
        self.assemblies
            .iter()
            .filter(|e| !e.value().is_complete())
            .count()
    }

    fn incomplete_bytes(&self) -> usize {
        self.assemblies
            .iter()
            .filter(|e| !e.value().is_complete())
            .map(|e| e.value().bytes_held())
            .sum()
    }

    fn try_evict_stale(&self, key: &AssemblyKey, gen: u64) {
        self.assemblies
            .remove_if(key, |_, s| s.generation == gen && !s.is_complete());
    }

    fn oldest_incomplete(&self) -> Option<(AssemblyKey, u64)> {
        self.assemblies
            .iter()
            .filter(|e| !e.value().is_complete())
            .min_by_key(|e| e.value().created_at)
            .map(|e| (e.key().clone(), e.value().generation))
    }

    fn largest_incomplete(&self) -> Option<(AssemblyKey, u64)> {
        self.assemblies
            .iter()
            .filter(|e| !e.value().is_complete())
            .max_by_key(|e| e.value().bytes_held())
            .map(|e| (e.key().clone(), e.value().generation))
    }

    /// Collect keys before mutation to release the iterator's shard locks. On removal, recheck
    /// that the assembly is at least `timeout` old and incomplete. A concurrent receive may
    /// have started a fresh generation or completed one that `receive_chunk` is about to take.
    pub fn gc(&self, timeout: Duration) {
        let expired = self.collect_expired(timeout);
        self.remove_stale(&expired, timeout);
    }

    fn collect_expired(&self, timeout: Duration) -> Vec<AssemblyKey> {
        self.assemblies
            .iter()
            .filter(|e| e.value().created_at.elapsed() >= timeout && !e.value().is_complete())
            .map(|e| e.key().clone())
            .collect()
    }

    /// A single-chunk value supersedes any pending assembly for this peer and key without
    /// waiting for GC. Does nothing if the entry is absent.
    pub fn drop_pending(&self, peer_id: &str, key: &str) {
        let asm_key: AssemblyKey = (peer_id.to_string(), key.to_string());
        self.assemblies.remove(&asm_key);
    }

    fn remove_stale(&self, keys: &[AssemblyKey], timeout: Duration) {
        for key in keys {
            self.assemblies.remove_if(key, |_, state| {
                state.created_at.elapsed() >= timeout && !state.is_complete()
            });
        }
    }

    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.assemblies.len()
    }

    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.assemblies.iter().map(|e| e.value().bytes_held()).sum()
    }
}

impl Default for ChunkAssembler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/transport/chunk_assembler/tests.rs"]
mod tests;
