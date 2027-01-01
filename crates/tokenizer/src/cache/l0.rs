//! L0: the exact-match cache from an input text to its token ids. A hit compares the entry's text
//! byte for byte, so a hash collision can cost a slot, never a wrong answer.

use std::{
    hash::{BuildHasher, BuildHasherDefault, Hasher},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use dashmap::DashMap;

use super::{activity::L0, sampler::Sampler};
use crate::traits::{Encoding, TokenIdType};

const EVICTION_SAMPLE_SIZE: usize = 8;
/// What an entry costs beyond its text and ids: the map slot, the value and
/// its timestamp, the shared ids, the index entry.
const ENTRY_OVERHEAD_BYTES: usize = 128;
/// The most ids a hit reads while it holds the entry's map shard. A longer entry is read after
/// the shard is released, so a fill waiting on the shard does not wait out its copy.
pub(super) const L0_HIT_READ_HELD_MAX_IDS: usize = 4 * 1024;
/// Byte budget when a caller gives none (`L0Cache::new`).
pub const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Its keys are key hashes already (see [`L0Cache::key`]), so a key passes through unchanged.
#[derive(Default, Clone, Copy)]
struct PassThrough(u64);

impl Hasher for PassThrough {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // Keys arrive through `write_u64`; anything else is folded in so the hasher stays total.
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3);
        }
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
}

struct CachedEntry {
    /// The text, compared byte for byte on every hit.
    text: Box<str>,
    add_special_tokens: bool,
    encoding: Arc<Encoding>,
    last_accessed: AtomicU64,
    bytes: usize,
}

pub(crate) enum L0Lookup<T> {
    Hit(T),
    Miss(L0Miss),
}

#[derive(Debug)]
pub(crate) struct L0Miss {
    hash: u64,
    add_special_tokens: bool,
}

pub struct L0Cache {
    map: DashMap<u64, CachedEntry, BuildHasherDefault<PassThrough>>,
    /// The key of every entry, for uniform eviction sampling. Also the lock
    /// that serializes inserts and evictions.
    index: Mutex<Vec<u64>>,
    keys: foldhash::fast::RandomState,
    max_entries: usize,
    max_bytes: usize,
    bytes: AtomicUsize,
    entries: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    access_counter: AtomicU64,
    sampler: Sampler,
}

impl L0Cache {
    /// A cache of at most `max_entries` entries and `DEFAULT_MAX_BYTES`.
    pub fn new(max_entries: usize) -> Self {
        Self::with_limits(max_entries, DEFAULT_MAX_BYTES)
    }

    /// A cache of at most `max_entries` entries and `max_bytes` bytes (texts, ids and per-entry
    /// overhead).
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let initial = max_entries.min(1024);
        Self {
            map: DashMap::with_capacity_and_hasher(initial, BuildHasherDefault::default()),
            index: Mutex::new(Vec::with_capacity(initial)),
            keys: foldhash::fast::RandomState::default(),
            max_entries,
            max_bytes,
            bytes: AtomicUsize::new(0),
            entries: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            access_counter: AtomicU64::new(0),
            sampler: Sampler::new(),
        }
    }

    #[inline]
    fn key(&self, text: &str, add_special_tokens: bool) -> u64 {
        let mut hasher = self.keys.build_hasher();
        hasher.write(text.as_bytes());
        hasher.write_u8(u8::from(add_special_tokens));
        hasher.finish()
    }

    /// Only fills advance the eviction clock.
    #[inline]
    fn next_timestamp(&self) -> u64 {
        self.access_counter.fetch_add(1, Ordering::Relaxed)
    }

    /// A hit reads the eviction clock without a read-modify-write of a line every caller shares.
    #[inline]
    fn hit_timestamp(&self) -> u64 {
        self.access_counter.load(Ordering::Relaxed)
    }

    /// `read` runs while the map's shard is held for an entry of at most
    /// [`L0_HIT_READ_HELD_MAX_IDS`] ids, and on a handle of its own after release for a longer one.
    #[inline]
    pub(crate) fn lookup<T>(
        &self,
        text: &str,
        add_special_tokens: bool,
        read: impl FnOnce(&Arc<Encoding>) -> T,
    ) -> L0Lookup<T> {
        if self.max_entries == 0 {
            self.misses.fetch_add(1, Ordering::Relaxed);
            L0.miss();
            return L0Lookup::Miss(L0Miss {
                hash: 0,
                add_special_tokens,
            });
        }
        let hash = self.key(text, add_special_tokens);
        if let Some(entry) = self.map.get(&hash) {
            if entry.add_special_tokens == add_special_tokens && *entry.text == *text {
                self.hits.fetch_add(1, Ordering::Relaxed);
                L0.hit(text.len());
                // Between two fills every hit reads the same clock: an entry
                // that already holds it is not written again.
                let stamp = self.hit_timestamp();
                if entry.last_accessed.load(Ordering::Relaxed) < stamp {
                    entry.last_accessed.store(stamp, Ordering::Relaxed);
                }
                let shared;
                let cached = if entry.encoding.token_ids().len() <= L0_HIT_READ_HELD_MAX_IDS {
                    &entry.encoding
                } else {
                    shared = Arc::clone(&entry.encoding);
                    drop(entry);
                    &shared
                };
                return L0Lookup::Hit(read(cached));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        L0.miss();
        L0Lookup::Miss(L0Miss {
            hash,
            add_special_tokens,
        })
    }

    /// The cached encoding of `key` under `add_special_tokens`, as an `Arc` clone, if there is one.
    #[inline]
    pub fn get(&self, key: &str, add_special_tokens: bool) -> Option<Arc<Encoding>> {
        match self.lookup(key, add_special_tokens, Arc::clone) {
            L0Lookup::Hit(encoding) => Some(encoding),
            L0Lookup::Miss(_) => None,
        }
    }

    /// The caller holds the index lock.
    fn evict_one(&self, index: &mut Vec<u64>) {
        let Some(position) = self
            .sampler
            .oldest(index.len(), EVICTION_SAMPLE_SIZE, |position| {
                self.map
                    .get(&index[position])
                    .map_or(0, |found| found.last_accessed.load(Ordering::Relaxed))
            })
        else {
            return;
        };
        let victim = index.swap_remove(position);
        if let Some((_, removed)) = self.map.remove(&victim) {
            self.bytes.fetch_sub(removed.bytes, Ordering::Relaxed);
            self.entries.fetch_sub(1, Ordering::Relaxed);
            L0.evict();
        }
    }

    /// `text` must be the text given to the lookup that produced `miss`; an entry over a quarter of
    /// the byte budget is not cached.
    pub(crate) fn fill(&self, miss: L0Miss, text: &str, ids: Vec<TokenIdType>) {
        if self.max_entries == 0 {
            return;
        }
        let L0Miss {
            hash,
            add_special_tokens,
        } = miss;
        let bytes = text.len() + ids.len() * 4 + ENTRY_OVERHEAD_BYTES;
        if bytes > self.max_bytes / 4 {
            return;
        }
        let entry = CachedEntry {
            text: text.into(),
            add_special_tokens,
            encoding: Arc::new(Encoding::Plain(ids)),
            last_accessed: AtomicU64::new(self.next_timestamp()),
            bytes,
        };
        let mut index = self
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // The slot holds the same text (filled first by a concurrent miss; replaced below) or
        // another text under the same hash, which keeps its slot so each key stays one entry.
        let replacing = match self.map.get(&hash) {
            Some(resident)
                if resident.add_special_tokens == add_special_tokens && *resident.text == *text =>
            {
                Some(resident.bytes)
            }
            Some(_) => return,
            None => None,
        };
        let incoming = bytes.saturating_sub(replacing.unwrap_or(0));
        let new_entry = replacing.is_none();
        while !index.is_empty()
            && ((new_entry && self.entries.load(Ordering::Relaxed) >= self.max_entries)
                || self.bytes.load(Ordering::Relaxed) + incoming > self.max_bytes)
        {
            self.evict_one(&mut index);
        }
        match self.map.insert(hash, entry) {
            Some(old) => {
                self.bytes.fetch_sub(old.bytes, Ordering::Relaxed);
            }
            None => {
                index.push(hash);
                self.entries.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Caches the ids of `value`; nothing else is kept.
    pub fn insert(&self, key: String, add_special_tokens: bool, value: Encoding) {
        if self.max_entries == 0 {
            return;
        }
        let ids = value.into_token_ids();
        let miss = L0Miss {
            hash: self.key(&key, add_special_tokens),
            add_special_tokens,
        };
        self.fill(miss, &key, ids);
    }

    pub fn len(&self) -> usize {
        self.entries.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes the entries count against the budget.
    pub fn bytes(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }

    pub fn stats(&self) -> CacheStats {
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total_requests = hits + misses;

        CacheStats {
            hits,
            misses,
            entries: self.len(),
            hit_rate: if total_requests > 0 {
                hits as f64 / total_requests as f64
            } else {
                0.0
            },
        }
    }

    /// Removes every entry and resets the statistics and the eviction clock.
    pub fn clear(&self) {
        let mut index = self
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.map.clear();
        index.clear();
        self.bytes.store(0, Ordering::Relaxed);
        self.entries.store(0, Ordering::Relaxed);
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.access_counter.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub hit_rate: f64,
}

#[cfg(test)]
mod tests {
    use dashmap::try_result::TryResult;

    use super::*;
    use crate::{traits::Encoding, *};

    fn mock_encoding(tokens: Vec<u32>) -> Encoding {
        Encoding::Plain(tokens)
    }

    fn filled(cache: &L0Cache, text: &str, ids: usize) {
        let L0Lookup::Miss(miss) = cache.lookup(text, false, Arc::clone) else {
            panic!("an empty cache misses");
        };
        cache.fill(miss, text, vec![7; ids]);
    }

    /// A write probe of the same key is refused while a read guard of the shard stands.
    fn shard_is_held(cache: &L0Cache, text: &str) -> bool {
        match cache.map.try_get_mut(&cache.key(text, false)) {
            TryResult::Locked => true,
            TryResult::Present(_) => false,
            TryResult::Absent => panic!("the entry of a hit is in the map"),
        }
    }

    #[test]
    fn a_hit_of_an_entry_at_the_bound_is_read_while_its_shard_is_held() {
        let cache = L0Cache::new(10);
        let text = "a text of the bound";
        filled(&cache, text, L0_HIT_READ_HELD_MAX_IDS);
        let L0Lookup::Hit((held, ids)) = cache.lookup(text, false, |cached| {
            (shard_is_held(&cache, text), cached.token_ids().len())
        }) else {
            panic!("the filled text hits");
        };
        assert_eq!(ids, L0_HIT_READ_HELD_MAX_IDS);
        assert!(
            held,
            "an entry of at most the bound is read under its shard"
        );
    }

    #[test]
    fn a_hit_of_an_entry_past_the_bound_is_read_once_its_shard_is_released() {
        let cache = L0Cache::new(10);
        let text = "a text past the bound";
        filled(&cache, text, L0_HIT_READ_HELD_MAX_IDS + 1);
        let L0Lookup::Hit((held, ids)) = cache.lookup(text, false, |cached| {
            (shard_is_held(&cache, text), cached.token_ids().len())
        }) else {
            panic!("the filled text hits");
        };
        assert_eq!(ids, L0_HIT_READ_HELD_MAX_IDS + 1);
        assert!(
            !held,
            "an entry past the bound is read after its shard is released"
        );
    }

    #[test]
    fn a_hit_never_moves_a_newer_stamp_back() {
        let cache = L0Cache::new(10);
        let text = "a text hit late";
        filled(&cache, text, 3);
        let key = cache.key(text, false);
        let newer = cache.hit_timestamp() + 5;
        cache
            .map
            .get(&key)
            .unwrap()
            .last_accessed
            .store(newer, Ordering::Relaxed);
        assert!(matches!(
            cache.lookup(text, false, Arc::clone),
            L0Lookup::Hit(_)
        ));
        let stamp = cache
            .map
            .get(&key)
            .unwrap()
            .last_accessed
            .load(Ordering::Relaxed);
        assert_eq!(
            stamp, newer,
            "a hit stamps only an entry older than the clock"
        );
    }

    #[test]
    fn test_basic_get_set() {
        let cache = L0Cache::new(10);

        assert!(cache.get("hello", false).is_none());

        cache.insert("hello".to_string(), false, mock_encoding(vec![1, 2, 3]));

        let result = cache.get("hello", false);
        assert!(result.is_some());
        assert_eq!(result.unwrap().token_ids(), &[1, 2, 3]);
    }

    #[test]
    fn test_add_special_tokens_flag_separates_entries() {
        let cache = L0Cache::new(10);

        cache.insert("hello".to_string(), false, mock_encoding(vec![1, 2, 3]));
        cache.insert(
            "hello".to_string(),
            true,
            mock_encoding(vec![100, 1, 2, 3, 101]),
        );

        let without = cache.get("hello", false).unwrap();
        let with = cache.get("hello", true).unwrap();
        assert_eq!(without.token_ids(), &[1, 2, 3]);
        assert_eq!(with.token_ids(), &[100, 1, 2, 3, 101]);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn test_eviction() {
        let cache = L0Cache::new(2);

        cache.insert("a".to_string(), false, mock_encoding(vec![1]));
        cache.insert("b".to_string(), false, mock_encoding(vec![2]));

        cache.insert("c".to_string(), false, mock_encoding(vec![3]));

        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn test_eviction_across_maps() {
        let cache = L0Cache::new(2);

        cache.insert("a".to_string(), false, mock_encoding(vec![1]));
        cache.insert("b".to_string(), false, mock_encoding(vec![2]));
        assert_eq!(cache.len(), 2);

        cache.insert("c".to_string(), true, mock_encoding(vec![3]));
        assert_eq!(cache.len(), 2, "total entries must not exceed max_entries");
    }

    #[test]
    fn test_stats() {
        let cache = L0Cache::new(10);

        cache.insert("test".to_string(), false, mock_encoding(vec![1, 2, 3]));

        let _ = cache.get("missing", false);

        let _ = cache.get("test", false);

        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hit_rate, 0.5);
    }

    #[test]
    fn test_clear() {
        let cache = L0Cache::new(10);

        cache.insert("test".to_string(), false, mock_encoding(vec![1, 2, 3]));
        assert_eq!(cache.len(), 1);

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.get("test", false).is_none());
    }

    #[test]
    fn test_concurrent_access() {
        use std::thread;

        let cache = Arc::new(L0Cache::new(1000));
        let mut handles = vec![];

        for i in 0..10 {
            let cache_clone = cache.clone();
            handles.push(thread::spawn(move || {
                let key = format!("key_{i}");
                cache_clone.insert(key.clone(), false, mock_encoding(vec![i as u32]));

                let result = cache_clone.get(&key, false);
                assert!(result.is_some());
            }));
        }

        for handle in handles {
            handle.join().unwrap();
        }

        assert_eq!(cache.len(), 10);
    }

    #[test]
    fn test_arc_reuse() {
        let cache = L0Cache::new(10);
        cache.insert("test".to_string(), false, mock_encoding(vec![1, 2, 3]));

        let arc1 = cache.get("test", false).unwrap();
        let arc2 = cache.get("test", false).unwrap();

        assert!(Arc::ptr_eq(&arc1, &arc2));
    }

    #[test]
    fn test_lru_eviction_keeps_frequently_accessed() {
        let cache = L0Cache::new(4);

        cache.insert(
            "system_prompt".to_string(),
            false,
            mock_encoding(vec![10, 20, 30]),
        );

        cache.insert("query_1".to_string(), false, mock_encoding(vec![1]));
        cache.insert("query_2".to_string(), false, mock_encoding(vec![2]));
        cache.insert("query_3".to_string(), false, mock_encoding(vec![3]));
        assert_eq!(cache.len(), 4);

        for i in 4..12 {
            let result = cache.get("system_prompt", false);
            assert!(
                result.is_some(),
                "system_prompt should still be in the cache after query_{} insertion",
                i - 1
            );

            cache.insert(format!("query_{i}"), false, mock_encoding(vec![i]));
        }

        let system_prompt = cache.get("system_prompt", false);
        assert!(
            system_prompt.is_some(),
            "system_prompt should survive eviction because it was recently accessed"
        );
        assert_eq!(system_prompt.unwrap().token_ids(), &[10, 20, 30]);

        assert!(cache.len() <= 4);

        let early_queries_remaining = (1..=3)
            .filter(|i| cache.get(&format!("query_{i}"), false).is_some())
            .count();
        assert_eq!(
            early_queries_remaining, 0,
            "all early one-off queries should have been evicted"
        );
    }

    #[test]
    fn test_lru_eviction_prefers_untouched_entries() {
        let cache = L0Cache::new(3);

        cache.insert("keep_me".to_string(), false, mock_encoding(vec![1]));
        cache.insert("stale_1".to_string(), false, mock_encoding(vec![2]));
        cache.insert("stale_2".to_string(), false, mock_encoding(vec![3]));

        let _ = cache.get("keep_me", false);

        cache.insert("new_entry".to_string(), false, mock_encoding(vec![4]));

        assert_eq!(cache.len(), 3);

        assert!(
            cache.get("keep_me", false).is_some(),
            "keep_me should survive eviction because it was recently accessed"
        );

        let stale_remaining = ["stale_1", "stale_2"]
            .iter()
            .filter(|k| cache.get(k, false).is_some())
            .count();
        assert!(
            stale_remaining < 2,
            "at least one stale entry should have been evicted"
        );
    }

    #[test]
    fn a_hit_stamps_the_clock_as_it_reads_and_only_a_fill_advances_it() {
        let cache = L0Cache::new(10);
        let clock = || cache.access_counter.load(Ordering::Relaxed);
        let stamp = |text: &str| {
            cache
                .map
                .get(&cache.key(text, false))
                .map(|entry| entry.last_accessed.load(Ordering::Relaxed))
        };
        cache.insert("a".to_string(), false, mock_encoding(vec![1]));
        cache.insert("b".to_string(), false, mock_encoding(vec![2]));
        assert_eq!((stamp("a"), stamp("b"), clock()), (Some(0), Some(1), 2));
        for _ in 0..3 {
            assert!(cache.get("a", false).is_some());
            assert!(cache.get("b", false).is_some());
        }
        assert_eq!(
            clock(),
            2,
            "six hits leave the clock where the fills left it"
        );
        assert_eq!(
            (stamp("a"), stamp("b")),
            (Some(2), Some(2)),
            "entries hit between two fills tie, newer than every entry filled before"
        );
        cache.insert("c".to_string(), false, mock_encoding(vec![3]));
        assert!(cache.get("a", false).is_some());
        assert_eq!((stamp("c"), stamp("a"), clock()), (Some(2), Some(3), 3));
    }

    #[test]
    fn entries_hold_plain_ids_whatever_came_in() {
        let cache = L0Cache::new(10);
        cache.insert("t".to_string(), false, Encoding::Tiktoken(vec![7, 8, 9]));
        let got = cache.get("t", false).unwrap();
        assert!(matches!(*got, Encoding::Plain(_)));
        assert_eq!(got.token_ids(), &[7, 8, 9]);
    }

    #[test]
    fn the_byte_bound_holds() {
        // Each entry: 4-byte key + 100 ids * 4 + overhead = 532 bytes.
        let cache = L0Cache::with_limits(1_000, 532 * 10);
        for i in 0..100u32 {
            cache.insert(format!("k{i:03}"), false, mock_encoding(vec![i; 100]));
            assert!(
                cache.bytes() <= 532 * 10,
                "{} bytes after {i}",
                cache.bytes()
            );
        }
        assert_eq!(cache.len(), 10);
        assert_eq!(cache.bytes(), 532 * 10);
    }

    #[test]
    fn an_entry_above_a_quarter_of_the_budget_is_not_cached() {
        let cache = L0Cache::with_limits(1_000, 4_000);
        cache.insert("big".to_string(), false, mock_encoding(vec![1; 300]));
        assert!(cache.get("big", false).is_none());
        assert_eq!(cache.len(), 0);
        cache.insert("small".to_string(), false, mock_encoding(vec![1; 10]));
        assert!(cache.get("small", false).is_some());
    }

    #[test]
    fn replacing_a_key_does_not_double_count() {
        let cache = L0Cache::with_limits(10, 100_000);
        cache.insert("k".to_string(), false, mock_encoding(vec![1; 10]));
        let once = cache.bytes();
        cache.insert("k".to_string(), false, mock_encoding(vec![2; 20]));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes(), once + 40);
        assert_eq!(cache.get("k", false).unwrap().token_ids(), &[2; 20]);
    }

    #[test]
    fn a_hot_set_survives_turnover() {
        let cache = L0Cache::new(100);
        let hot: Vec<String> = (0..10).map(|i| format!("hot{i}")).collect();
        for key in &hot {
            cache.insert(key.clone(), false, mock_encoding(vec![1]));
        }
        for i in 0..20_000u32 {
            cache.insert(format!("cold{i}"), false, mock_encoding(vec![i]));
            if i % 5 == 0 {
                for key in &hot {
                    assert!(
                        cache.get(key, false).is_some(),
                        "{key} lost after {i} inserts"
                    );
                }
            }
        }
        assert_eq!(cache.len(), 100);
    }

    #[test]
    fn a_miss_filled_is_a_hit_with_the_same_ids() {
        let cache = L0Cache::new(10);
        let text = "<|im_start|>user\nhello<|im_end|>";
        let L0Lookup::Miss(miss) = cache.lookup(text, true, Arc::clone) else {
            panic!("an empty cache misses");
        };
        cache.fill(miss, text, vec![5, 6, 7]);
        let L0Lookup::Hit(hit) = cache.lookup(text, true, Arc::clone) else {
            panic!("the filled text hits");
        };
        assert_eq!(hit.token_ids(), &[5, 6, 7]);
        assert!(matches!(
            cache.lookup(text, false, Arc::clone),
            L0Lookup::Miss(_)
        ));
        let stats = cache.stats();
        assert_eq!((stats.hits, stats.misses, stats.entries), (1, 2, 1));
    }

    #[test]
    fn texts_that_differ_in_one_byte_are_distinct_entries() {
        let cache = L0Cache::new(10);
        let base = "the same long paragraph, repeated ".repeat(400);
        let variants = [
            base.clone(),
            format!("{base}."),
            format!(
                "{}X{}",
                &base[..base.len() / 2],
                &base[base.len() / 2 + 1..]
            ),
            base[..base.len() - 1].to_string(),
        ];
        for (i, text) in variants.iter().enumerate() {
            assert!(
                cache.get(text, false).is_none(),
                "variant {i} before its insert"
            );
            cache.insert(text.clone(), false, mock_encoding(vec![i as u32; 3]));
        }
        for (i, text) in variants.iter().enumerate() {
            assert_eq!(
                cache.get(text, false).unwrap().token_ids(),
                &[i as u32; 3],
                "variant {i}"
            );
        }
        assert_eq!(cache.len(), variants.len());
    }

    #[test]
    fn a_fill_for_a_text_filled_meanwhile_replaces_it_once() {
        let cache = L0Cache::with_limits(10, 100_000);
        let text = "shared prompt";
        let L0Lookup::Miss(first) = cache.lookup(text, false, Arc::clone) else {
            panic!("miss");
        };
        let L0Lookup::Miss(second) = cache.lookup(text, false, Arc::clone) else {
            panic!("miss");
        };
        cache.fill(first, text, vec![1; 10]);
        let once = cache.bytes();
        cache.fill(second, text, vec![2; 20]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes(), once + 40);
        assert_eq!(cache.get(text, false).unwrap().token_ids(), &[2; 20]);
    }

    #[test]
    fn two_texts_under_one_key_keep_the_resident_and_never_cross() {
        // A 64-bit collision cannot be produced on demand, so the misses are forged with one key.
        let cache = L0Cache::new(10);
        let forged = |hash| L0Miss {
            hash,
            add_special_tokens: false,
        };
        cache.fill(forged(7), "first", vec![1]);
        cache.fill(forged(7), "second", vec![2]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.index.lock().unwrap().as_slice(), &[7]);
        let resident = cache.map.get(&7).unwrap();
        assert_eq!(&*resident.text, "first");
        drop(resident);
        assert!(cache.get("second", false).is_none());
        // A real lookup of "first" computes its own key, not the forged one.
        assert!(cache.get("first", false).is_none());
    }

    #[test]
    fn eviction_tracks_entries_by_key() {
        let cache = L0Cache::with_limits(3, 1 << 20);
        for i in 0..6u32 {
            let text = format!("prompt {i}");
            let L0Lookup::Miss(miss) = cache.lookup(&text, false, Arc::clone) else {
                panic!("miss");
            };
            cache.fill(miss, &text, vec![i; 4]);
            assert!(cache.len() <= 3, "{} entries after fill {i}", cache.len());
            assert_eq!(cache.index.lock().unwrap().len(), cache.len());
        }
        let live: usize = (0..6u32)
            .filter(|i| cache.get(&format!("prompt {i}"), false).is_some())
            .count();
        assert_eq!(live, 3);
        let expected: usize = (0..6u32)
            .filter(|i| cache.get(&format!("prompt {i}"), false).is_some())
            .map(|i| format!("prompt {i}").len() + 16 + ENTRY_OVERHEAD_BYTES)
            .sum();
        assert_eq!(cache.bytes(), expected);
    }

    #[test]
    fn zero_max_entries_stores_nothing_via_insert_or_fill() {
        for cache in [
            L0Cache::new(0),
            L0Cache::with_limits(0, 100_000),
            L0Cache::with_limits(0, 0),
        ] {
            cache.insert("hello".to_string(), false, mock_encoding(vec![1, 2]));
            cache.insert("hello".to_string(), true, mock_encoding(vec![3, 4]));
            cache.insert("world".to_string(), false, mock_encoding(vec![5, 6]));

            assert_eq!(cache.len(), 0);
            assert!(cache.is_empty());
            assert_eq!(cache.bytes(), 0);
            assert!(cache.map.is_empty());
            assert!(cache.index.lock().unwrap().is_empty());
            assert_eq!(cache.access_counter.load(Ordering::Relaxed), 0);

            assert!(cache.get("hello", false).is_none());
            assert!(cache.get("hello", true).is_none());
            assert!(cache.get("world", false).is_none());

            let L0Lookup::Miss(miss) = cache.lookup("hello", false, Arc::clone) else {
                panic!("zero-capacity cache must miss");
            };
            cache.fill(miss, "hello", vec![1, 2]);
            cache.fill(
                L0Miss {
                    hash: 42,
                    add_special_tokens: false,
                },
                "forged",
                vec![7, 8],
            );

            assert_eq!(cache.len(), 0);
            assert!(cache.is_empty());
            assert_eq!(cache.bytes(), 0);
            assert!(cache.map.is_empty());
            assert!(cache.index.lock().unwrap().is_empty());
            assert_eq!(cache.access_counter.load(Ordering::Relaxed), 0);
            assert!(cache.get("hello", false).is_none());

            let stats = cache.stats();
            assert_eq!((stats.hits, stats.misses, stats.entries), (0, 5, 0));
            assert_eq!(stats.hit_rate, 0.0);
        }
    }

    #[test]
    fn max_entries_one_still_stores_and_evicts_to_one() {
        let cache = L0Cache::with_limits(1, 100_000);
        cache.insert("a".to_string(), false, mock_encoding(vec![1]));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get("a", false).unwrap().token_ids(), &[1]);

        cache.insert("b".to_string(), false, mock_encoding(vec![2]));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get("b", false).unwrap().token_ids(), &[2]);
        assert!(cache.get("a", false).is_none());
    }

    #[test]
    fn cached_tokenizer_with_zero_l0_max_entries_stores_no_entries() {
        let cached = CachedTokenizer::new(
            Arc::new(MockTokenizer::new()),
            CacheConfig {
                enable_l0: true,
                l0_max_entries: 0,
                enable_l1: false,
                ..CacheConfig::default()
            },
        );
        let first = cached.encode("hello world", false).unwrap();
        let second = cached.encode("hello world", false).unwrap();
        assert_eq!(first.token_ids(), second.token_ids());

        let stats = cached.cache_stats().expect("l0 enabled");
        assert_eq!((stats.hits, stats.misses, stats.entries), (0, 2, 0));
    }
}
