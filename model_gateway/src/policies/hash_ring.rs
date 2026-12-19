//! Consistent hashing over URLs lets policies and tests build rings without `Worker` objects.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use smg_grand_central::{
    engine::WorkerId,
    policies::consistent_hashing::{Head, LentRing},
};

use super::prefix_hash::PrefixHashPolicy;

/// 150 virtual nodes per worker balance distribution against memory use.
const VIRTUAL_NODES_PER_WORKER: usize = 150;

const INLINE_VISITED_WORDS: usize = 8;

/// One bit per URL index skips duplicate virtual nodes without allocating a set.
enum Visited {
    Inline([u64; INLINE_VISITED_WORDS]),
    Heap(Vec<u64>),
}

impl Visited {
    fn for_workers(workers: usize) -> Self {
        let words = workers.div_ceil(64);
        if words <= INLINE_VISITED_WORDS {
            Self::Inline([0; INLINE_VISITED_WORDS])
        } else {
            Self::Heap(vec![0; words])
        }
    }

    /// Marks the worker at `index`; whether this is its first mark.
    fn mark(&mut self, index: usize) -> bool {
        let words: &mut [u64] = match self {
            Self::Inline(words) => words,
            Self::Heap(words) => words,
        };
        let bit = 1u64 << (index % 64);
        let word = &mut words[index / 64];
        let first = *word & bit == 0;
        *word |= bit;
        first
    }
}

/// Virtual nodes spread keys across workers so adding or removing one moves roughly 1/N
/// of the keys. BLAKE3 keeps positions stable across Rust versions.
#[derive(Debug, Clone)]
pub struct HashRing {
    /// Sorted `(position, url_index)` pairs let reconciliation copy entries without
    /// touching a reference count per virtual node.
    entries: Arc<[(u64, u32)]>,
    urls: Arc<[Arc<str>]>,
    /// [`WorkerId::from_address`] in URL order, hashed once on entry for [`LentRing::walk_ids`].
    ids: Arc<[WorkerId]>,
}

fn vnodes_for(url: &str, url_index: u32) -> impl Iterator<Item = (u64, u32)> + '_ {
    (0..VIRTUAL_NODES_PER_WORKER).map(move |vnode| {
        (
            HashRing::hash_position(&format!("{url}#{vnode}")),
            url_index,
        )
    })
}

impl HashRing {
    /// Keep the first occurrence of each URL so duplicates never gain extra ring weight.
    pub fn new<I>(urls: I) -> Self
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let iter = urls.into_iter();
        let (lower, _) = iter.size_hint();
        let mut seen: HashSet<Arc<str>> = HashSet::with_capacity(lower);
        let mut urls: Vec<Arc<str>> = Vec::with_capacity(lower);
        for url in iter {
            let url: Arc<str> = Arc::from(url.as_ref());
            if seen.insert(Arc::clone(&url)) {
                urls.push(url);
            }
        }
        let mut entries: Vec<(u64, u32)> =
            Vec::with_capacity(urls.len().saturating_mul(VIRTUAL_NODES_PER_WORKER));

        for (index, url) in urls.iter().enumerate() {
            entries.extend(vnodes_for(url, index as u32));
        }

        entries.sort_unstable_by_key(|(pos, _)| *pos);

        Self {
            entries: Arc::from(entries.into_boxed_slice()),
            ids: urls.iter().map(|url| WorkerId::from_address(url)).collect(),
            urls: Arc::from(urls.into_boxed_slice()),
        }
    }

    /// Match the virtual nodes of [`Self::new`] for `urls`. Only new URLs need virtual-node
    /// hashes and sorting because retained URLs keep their positions.
    pub fn updated<I>(&self, urls: I) -> Self
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let mut desired: HashSet<String> = HashSet::new();
        let mut added: Vec<Arc<str>> = Vec::new();
        let existing: HashMap<&str, u32> = self
            .urls
            .iter()
            .enumerate()
            .map(|(index, url)| (&**url, index as u32))
            .collect();
        for url in urls {
            let url = url.as_ref();
            if desired.insert(url.to_string()) && !existing.contains_key(url) {
                added.push(Arc::from(url));
            }
        }

        if added.is_empty() && desired.len() == self.urls.len() {
            return self.clone();
        }

        // Remap retained URLs to their new indices; u32::MAX marks removal.
        let mut new_urls: Vec<Arc<str>> = Vec::with_capacity(desired.len());
        let mut new_ids: Vec<WorkerId> = Vec::with_capacity(desired.len());
        let mut remap: Vec<u32> = vec![u32::MAX; self.urls.len()];
        for (index, url) in self.urls.iter().enumerate() {
            if desired.contains(&**url) {
                remap[index] = new_urls.len() as u32;
                new_urls.push(Arc::clone(url));
                new_ids.push(self.ids[index]);
            }
        }

        let mut added_vnodes: Vec<(u64, u32)> =
            Vec::with_capacity(added.len().saturating_mul(VIRTUAL_NODES_PER_WORKER));
        for url in added {
            let index = new_urls.len() as u32;
            added_vnodes.extend(vnodes_for(&url, index));
            new_ids.push(WorkerId::from_address(&url));
            new_urls.push(url);
        }
        added_vnodes.sort_unstable_by_key(|(pos, _)| *pos);

        let mut merged: Vec<(u64, u32)> =
            Vec::with_capacity(new_urls.len().saturating_mul(VIRTUAL_NODES_PER_WORKER));
        let mut pending = added_vnodes.into_iter().peekable();
        for &(pos, index) in self.entries.iter() {
            let new_index = remap[index as usize];
            if new_index == u32::MAX {
                continue;
            }
            while let Some(vnode) = pending.next_if(|&(added_pos, _)| added_pos <= pos) {
                merged.push(vnode);
            }
            merged.push((pos, new_index));
        }
        merged.extend(pending);

        Self {
            entries: Arc::from(merged.into_boxed_slice()),
            urls: Arc::from(new_urls.into_boxed_slice()),
            ids: Arc::from(new_ids.into_boxed_slice()),
        }
    }

    /// An exact order match proves membership without hashing or allocating. A mismatch
    /// is inconclusive because [`Self::updated`] also recognizes reordered URLs.
    pub(crate) fn is_over<I>(&self, urls: I) -> bool
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let mut own = self.urls.iter();
        urls.into_iter()
            .all(|url| own.next().is_some_and(|own| &**own == url.as_ref()))
            && own.next().is_none()
    }

    /// Retained URLs keep their relative order and additions follow them.
    pub(crate) fn urls(&self) -> &Arc<[Arc<str>]> {
        &self.urls
    }

    #[cfg(test)]
    pub(crate) fn shares_positions_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.entries, &other.entries)
    }

    #[inline]
    #[expect(
        clippy::expect_used,
        reason = "blake3 always produces 32 bytes — converting a fixed 8-byte slice to [u8; 8] is infallible"
    )]
    pub(crate) fn hash_position(s: &str) -> u64 {
        let hash = blake3::hash(s.as_bytes());
        u64::from_le_bytes(
            hash.as_bytes()[..8]
                .try_into()
                .expect("blake3 hash is always 32 bytes, slicing first 8 is infallible"),
        )
    }

    /// Find the first healthy URL clockwise at or after the key, checking each worker at
    /// most once. An `O(log n)` search locates the start. Visited marks fit on the stack
    /// through `64 * INLINE_VISITED_WORDS` (512) workers and use one vector beyond that.
    pub fn find_healthy_url<F>(&self, key: &str, is_healthy: F) -> Option<&str>
    where
        F: Fn(&str) -> bool,
    {
        self.walk_from(Self::hash_position(key), |_, url| is_healthy(url))
    }

    /// Share the walk with Grand Central so both visit workers in the same order from
    /// `position`, wrapping until `take` accepts a URL or the ring is exhausted.
    #[inline]
    fn walk_from(&self, position: u64, mut take: impl FnMut(usize, &str) -> bool) -> Option<&str> {
        if self.entries.is_empty() {
            return None;
        }

        let start = self.entries.partition_point(|(pos, _)| *pos < position);

        let mut visited = Visited::for_workers(self.worker_count());

        for i in 0..self.entries.len() {
            let (_, index) = self.entries[(start + i) % self.entries.len()];
            if !visited.mark(index as usize) {
                continue;
            }

            let url_str: &str = &self.urls[index as usize];
            if take(index as usize, url_str) {
                return Some(url_str);
            }
        }

        None
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Get the number of entries in the ring (including virtual nodes).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn worker_count(&self) -> usize {
        self.urls.len()
    }
}

/// Grand Central borrows the ring without copying. Key positions must match gateway
/// lookups and prompt heads must match `PrefixHashPolicy::head_position`.
impl LentRing for HashRing {
    fn position(&self, key: &str) -> u64 {
        Self::hash_position(key)
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        Some(PrefixHashPolicy::head_position(head))
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.walk_from(position, |_, url| take(url));
    }

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.walk_from(position, |place, _| take(self.ids[place]));
    }
}

/// When no ring is available, provide key and head positions but no workers. Grand Central
/// then uses the key position modulo the eligible worker count, as in
/// `ConsistentHashingPolicy::find_by_consistent_hash`.
///
/// In the engine's prefix profile a head with a position but no match falls through to
/// fewest requests in flight, like `prefix_hash` choosing least load without a ring.
/// Omitting the position would send the head to the engine's own ring.
#[derive(Debug)]
pub(crate) struct Unfilled;

impl LentRing for Unfilled {
    fn position(&self, key: &str) -> u64 {
        HashRing::hash_position(key)
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        Some(PrefixHashPolicy::head_position(head))
    }

    fn walk(&self, _: u64, _: &mut dyn FnMut(&str) -> bool) {}
}

#[cfg(test)]
#[path = "../../tests/unit/policies/hash_ring/tests.rs"]
mod tests;
