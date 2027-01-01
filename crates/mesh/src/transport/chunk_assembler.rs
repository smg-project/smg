//! No retries: after a lost chunk the application must regenerate the value. Gossip GC expires
//! partials at least 30 s old.

use std::{
    cmp::Ordering,
    mem::size_of,
    time::{Duration, Instant},
};

use bytes::Bytes;
use dashmap::{mapref::entry::Entry, DashMap};

/// Default cap on partial assemblies held at once across all peers, so a sender that keeps using
/// new keys cannot grow them without bound.
pub const DEFAULT_MAX_CONCURRENT_ASSEMBLIES: usize = 20;

/// Default byte budget across all partial assemblies, independent of sender payload limits.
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
    payload_bytes: usize,
    chunks: Vec<Option<Bytes>>,
    created_at: Instant,
}

#[cfg(test)]
thread_local! {
    static SLOT_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BOUND_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn slot_len(slot: Option<&Bytes>) -> usize {
    #[cfg(test)]
    SLOT_READS.set(SLOT_READS.get() + 1);
    slot.map_or(0, Bytes::len)
}

impl AssemblyState {
    fn new(generation: u64, total: u32, index: usize, data: Bytes) -> Self {
        let mut state = Self {
            generation,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None; total as usize],
            created_at: Instant::now(),
        };
        state.fill(index, data);
        state
    }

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

    fn assemble(self) -> Vec<Bytes> {
        let mut out = Vec::with_capacity(self.chunks.len());
        out.extend(self.chunks.into_iter().flatten());
        out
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

    /// Returns fragments only if the generation is still complete when removed; newer generations
    /// replace, older ones are ignored.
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

        match self.assemblies.entry(asm_key) {
            Entry::Occupied(mut occ) => match generation.cmp(&occ.get().generation) {
                Ordering::Less => return None,
                Ordering::Equal => {
                    let state = occ.get_mut();
                    if state.chunks.len() != total as usize {
                        return None;
                    }
                    state.fill(index as usize, data);
                    if state.is_complete() {
                        return Some(occ.remove().assemble());
                    }
                }
                Ordering::Greater => {
                    if total == 1 {
                        occ.remove();
                        return Some(vec![data]);
                    }
                    *occ.get_mut() = AssemblyState::new(generation, total, index as usize, data);
                }
            },
            Entry::Vacant(slot) => {
                if total == 1 {
                    return Some(vec![data]);
                }
                slot.insert(AssemblyState::new(generation, total, index as usize, data));
            }
        }

        self.enforce_bounds();
        None
    }

    /// Exclude complete entries from the bound checks and evictions here while `receive_chunk`
    /// takes them.
    fn enforce_bounds(&self) {
        let (mut count, mut bytes) = self.incomplete_stats();
        while count > self.max_concurrent {
            let Some((k, gen)) = self.oldest_incomplete() else {
                break;
            };
            self.try_evict_stale(&k, gen);
            (count, bytes) = self.incomplete_stats();
        }
        while bytes > self.max_bytes {
            let Some((k, gen)) = self.largest_incomplete() else {
                break;
            };
            self.try_evict_stale(&k, gen);
            (_, bytes) = self.incomplete_stats();
        }
    }

    fn incomplete_stats(&self) -> (usize, usize) {
        #[cfg(test)]
        BOUND_SCANS.set(BOUND_SCANS.get() + 1);
        let mut count = 0;
        let mut bytes = 0;
        for entry in &self.assemblies {
            let state = entry.value();
            if !state.is_complete() {
                count += 1;
                bytes += state.bytes_held();
            }
        }
        (count, bytes)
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

    /// Keys are collected first: removing during `DashMap` iteration can deadlock on a shard lock.
    /// Recheck on removal: a concurrent receive may have started a fresh generation or completed
    /// one that `receive_chunk` is about to take.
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

    /// Discard any partial assembly for `peer_id` and `key` at once, as when a single-chunk value
    /// supersedes it.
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
