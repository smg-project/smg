use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use dashmap::DashMap;

/// A thread-safe map from string keys to byte values that counts its changes.
#[derive(Debug, Clone)]
pub struct KvStore {
    store: Arc<DashMap<String, Vec<u8>>>,
    generation: Arc<AtomicU64>,
}

impl KvStore {
    pub fn new() -> Self {
        Self {
            store: Arc::new(DashMap::new()),
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Current generation (mutation counter).
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Inserts or replaces the value of `key`, returning the old value.
    pub fn insert(&self, key: String, value: Vec<u8>) -> Option<Vec<u8>> {
        self.generation.fetch_add(1, Ordering::Release);
        self.store.insert(key, value)
    }

    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        self.store.get(key).map(|v| v.value().clone())
    }

    pub fn remove(&self, key: &str) -> Option<Vec<u8>> {
        self.generation.fetch_add(1, Ordering::Release);
        self.store.remove(key).map(|(_, v)| v)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.store.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }

    /// Get all keys without cloning values.
    pub fn keys(&self) -> Vec<String> {
        self.store.iter().map(|entry| entry.key().clone()).collect()
    }
}

impl Default for KvStore {
    fn default() -> Self {
        Self::new()
    }
}
