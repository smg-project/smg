#[cfg(feature = "in-process")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use super::*;
use crate::engine::prompt_hashes::PromptHashes;

#[cfg(feature = "in-process")]
struct DummyCache {
    holds: AtomicBool,
    depth: AtomicUsize,
}

#[cfg(feature = "in-process")]
impl DummyCache {
    fn new(holds: bool, depth: usize) -> Self {
        Self {
            holds: AtomicBool::new(holds),
            depth: AtomicUsize::new(depth),
        }
    }
}

#[cfg(feature = "in-process")]
impl ExternalPrefixCache for DummyCache {
    fn holds_a_block(&self) -> bool {
        self.holds.load(Ordering::Acquire)
    }

    fn prefix_blocks(&self, _block_hashes: &[u64], _block_size: u32) -> u32 {
        self.depth.load(Ordering::Acquire) as u32
    }
}

struct DefaultTraitCache;

impl ExternalPrefixCache for DefaultTraitCache {
    fn prefix_blocks(&self, block_hashes: &[u64], _block_size: u32) -> u32 {
        block_hashes.len() as u32
    }
}

struct DefaultCaches;

impl ExternalPrefixCaches for DefaultCaches {
    fn cache(&self, _model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
        None
    }
}

#[test]
fn external_prefix_cache_defaults_and_invalidation_noop() {
    let cache = DefaultTraitCache;
    assert!(cache.holds_a_block());
    assert_eq!(cache.prefix_blocks(&[1, 2, 3], 16), 3);
    // Default `invalidate_from` must be a safe no-op.
    cache.invalidate_from(&[1, 2, 3], 1);
}

#[test]
fn external_prefix_caches_default_block_size_is_none() {
    let caches = DefaultCaches;
    assert!(caches.cache("model-a").is_none());
    assert_eq!(caches.block_size("model-a"), None);
}

#[cfg(feature = "in-process")]
#[test]
fn shared_external_cache_serves_any_model() {
    let inner = Arc::new(DummyCache::new(true, 4));
    let shared = SharedExternalCache(Arc::clone(&inner) as Arc<dyn ExternalPrefixCache>);
    let a = shared.cache("model-a").expect("shared cache for model-a");
    let b = shared.cache("model-b").expect("shared cache for model-b");
    assert!(a.holds_a_block());
    assert_eq!(a.prefix_blocks(&[10, 20], 16), 4);
    assert_eq!(b.prefix_blocks(&[10, 20], 16), 4);
    assert_eq!(shared.block_size("model-a"), None);
    inner.holds.store(false, Ordering::Release);
    assert!(!b.holds_a_block());
}

#[test]
fn chain_block_hash_is_deterministic_and_position_sensitive() {
    let h1 = 0x1111_2222_3333_4444u64;
    let h2 = 0x5555_6666_7777_8888u64;

    let ab = chain_block_hash(Some(chain_block_hash(None, h1)), h2);
    let ba = chain_block_hash(Some(chain_block_hash(None, h2)), h1);
    assert_eq!(ab, chain_block_hash(Some(chain_block_hash(None, h1)), h2));
    assert_ne!(ab, ba, "reordered blocks must produce distinct prefix keys");

    // Repeated identical block content at different positions must yield distinct prefix keys.
    let p1 = chain_block_hash(None, h1);
    let p2 = chain_block_hash(Some(p1), h1);
    let p3 = chain_block_hash(Some(p2), h1);
    assert_ne!(p1, p2);
    assert_ne!(p2, p3);
    assert_ne!(p1, p3);
}

#[test]
fn hash_token_blocks_matches_prompt_hashes_contract() {
    assert!(PromptHashes::hash_token_blocks(&[], 16, 0).is_empty());
    assert!(PromptHashes::hash_token_blocks(&[1, 2, 3], 0, 0).is_empty());
    // Sub-block inputs (< block_size) produce no hashes so mirrors never store unverifiable keys.
    assert!(PromptHashes::hash_token_blocks(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 16, 0).is_empty());

    let tokens: Vec<u32> = (0..48).collect();
    let hashes = PromptHashes::hash_token_blocks(&tokens, 16, 0);
    assert_eq!(hashes.len(), 3);
    // Trailing partial block is dropped (50 tokens at block_size=16 -> same 3 whole blocks).
    let with_tail: Vec<u32> = (0..50).collect();
    assert_eq!(PromptHashes::hash_token_blocks(&with_tail, 16, 0), hashes);
    // Identical prefix yields identical leading block hashes.
    let extended: Vec<u32> = (0..64).collect();
    let ext_hashes = PromptHashes::hash_token_blocks(&extended, 16, 0);
    assert_eq!(ext_hashes.len(), 4);
    assert_eq!(&ext_hashes[..3], &hashes[..]);

    // Different event seed produces different block hashes.
    let seeded = PromptHashes::hash_token_blocks(&tokens, 16, 42);
    assert_eq!(seeded.len(), 3);
    assert_ne!(seeded, hashes);
}

#[test]
fn chain_index_and_sharded_chain_index_implement_external_prefix_cache() {
    use kv_index::StoredBlock;

    let hashes = PromptHashes::hash_token_blocks(&(0..64).collect::<Vec<_>>(), 16, 0);
    let b0 = SequenceHash(hashes[0]);
    let b1 = SequenceHash(chain_block_hash(Some(b0.0), hashes[1]));
    let b2 = SequenceHash(chain_block_hash(Some(b1.0), hashes[2]));
    let stored = vec![
        StoredBlock {
            seq_hash: b0,
            content_hash: ContentHash(hashes[0]),
        },
        StoredBlock {
            seq_hash: b1,
            content_hash: ContentHash(hashes[1]),
        },
        StoredBlock {
            seq_hash: b2,
            content_hash: ContentHash(hashes[2]),
        },
    ];

    let chain = ChainIndex::with_external_capacity(8, 64);
    let sharded = ShardedChainIndex::with_external_capacity(2, 8, 64);
    for cache in [&chain as &dyn ExternalPrefixCache, &sharded] {
        assert!(!cache.holds_a_block());
        assert_eq!(cache.prefix_blocks(&hashes, 16), 0);
    }

    chain
        .apply_external_stored(0, &stored, None, None)
        .expect("store chain external blocks");
    sharded
        .apply_external_stored(0, &stored, None, None)
        .expect("store sharded external blocks");

    for cache in [&chain as &dyn ExternalPrefixCache, &sharded] {
        assert!(cache.holds_a_block());
        assert_eq!(cache.prefix_blocks(&hashes, 16), 3);
        cache.invalidate_from(&hashes, 1);
        assert_eq!(cache.prefix_blocks(&hashes, 16), 1);
        assert!(cache.holds_a_block());
        cache.invalidate_from(&hashes, 0);
        assert_eq!(cache.prefix_blocks(&hashes, 16), 0);
        assert!(!cache.holds_a_block());
    }

    // Disabled (`external_capacity == 0`) stays inert and ignores stores.
    let disabled = ChainIndex::with_max_workers(8);
    let disabled_sharded = ShardedChainIndex::new(2, 8);
    assert!(!ExternalPrefixCache::holds_a_block(&disabled));
    assert!(!ExternalPrefixCache::holds_a_block(&disabled_sharded));
    assert_eq!(
        ExternalPrefixCache::prefix_blocks(&disabled, &hashes, 16),
        0
    );
    assert_eq!(
        ExternalPrefixCache::prefix_blocks(&disabled_sharded, &hashes, 16),
        0
    );
}
