use std::{any::Any, sync::Arc};

use dashmap::{mapref::entry::Entry, DashMap};
use rustc_hash::FxBuildHasher;
use thiserror::Error;
use tokio::sync::Mutex;
use tracing::{debug, info};
use uuid::Uuid;

use crate::traits::Tokenizer;

type Meta = Arc<dyn Any + Send + Sync>;

/// Outcome of a tokenizer load operation
#[derive(Debug, Clone)]
pub enum LoadOutcome {
    Loaded { id: String },
    AlreadyExists { id: String },
}

impl LoadOutcome {
    /// The ID, for either outcome.
    pub fn id(&self) -> &str {
        match self {
            LoadOutcome::Loaded { id } => id,
            LoadOutcome::AlreadyExists { id } => id,
        }
    }

    pub fn is_newly_loaded(&self) -> bool {
        matches!(self, LoadOutcome::Loaded { .. })
    }
}

/// Error type for tokenizer loading operations
#[derive(Debug, Error)]
pub enum LoadError {
    #[error("tokenizer name cannot be empty")]
    EmptyName,
    #[error("tokenizer source cannot be empty")]
    EmptySource,
    #[error("{0}")]
    LoadFailed(String),
}

/// Metadata and tokenizer instance for a registered tokenizer.
#[derive(Clone)]
pub struct TokenizerEntry {
    pub id: String,
    pub name: String,
    pub source: String,
    pub tokenizer: Arc<dyn Tokenizer>,
}

/// Tokenizers keyed by UUID, with a name -> UUID secondary index
///
/// - Concurrent access through `DashMap`. The two lookup maps hash with Fx: their keys are the
///   operator's ids and names, and a request's string only looks one up, never inserts one.
///   They are read on every request.
/// - Per-name locking prevents duplicate loading.
pub struct TokenizerRegistry {
    /// Loaded tokenizers by UUID
    tokenizers: DashMap<String, TokenizerEntry, FxBuildHasher>,
    /// Every `(id, meta)` in `name_to_id` has a live `tokenizers[id]` entry, `name_to_id` is
    /// written last (under `publish_lock` and its shard write lock) and removed first, and
    /// `get_meta_or_entry` returns an entry only while `name_to_id` publishes its ID.
    name_to_id: DashMap<String, (String, Option<Meta>), FxBuildHasher>,
    loading_locks: DashMap<String, Arc<Mutex<()>>>,
    /// Writer-only mutex serializing final publication (`load_with_meta`, `register`) with `clear`.
    publish_lock: std::sync::Mutex<()>,
}

/// Removes the loading lock entry only when no other load holds the lock; declared before the mutex
/// guard in `load` so it drops after it, and `remove_if` shares `entry`'s shard lock.
struct LoadingLockGuard<'a> {
    locks: &'a DashMap<String, Arc<Mutex<()>>>,
    key: String,
}

impl Drop for LoadingLockGuard<'_> {
    fn drop(&mut self) {
        self.locks
            .remove_if(&self.key, |_, lock| Arc::strong_count(lock) == 1);
    }
}

impl TokenizerRegistry {
    pub fn new() -> Self {
        Self {
            tokenizers: DashMap::with_hasher(FxBuildHasher),
            name_to_id: DashMap::with_hasher(FxBuildHasher),
            loading_locks: DashMap::new(),
            publish_lock: std::sync::Mutex::new(()),
        }
    }

    pub fn generate_id() -> String {
        Uuid::now_v7().to_string()
    }

    /// Load and register a tokenizer.
    pub async fn load<F, Fut>(
        &self,
        id: &str,
        name: &str,
        source: &str,
        loader: F,
    ) -> Result<LoadOutcome, LoadError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<dyn Tokenizer>, String>>,
    {
        let load = || async move { loader().await.map(|t| (t, None)) };
        self.load_with_meta(id, name, source, load).await
    }

    /// Like [`Self::load`], attaching opaque caller metadata atomically with `name`'s publication.
    pub async fn load_with_meta<Fut>(
        &self,
        id: &str,
        name: &str,
        source: &str,
        loader: impl FnOnce() -> Fut,
    ) -> Result<LoadOutcome, LoadError>
    where
        Fut: std::future::Future<Output = Result<(Arc<dyn Tokenizer>, Option<Meta>), String>>,
    {
        if name.is_empty() {
            return Err(LoadError::EmptyName);
        }
        if source.is_empty() {
            return Err(LoadError::EmptySource);
        }

        // Fast path: already loaded by name
        if let Some(existing_id) = self.name_to_id.get(name) {
            debug!("Tokenizer already registered for name: {}", name);
            return Ok(LoadOutcome::AlreadyExists {
                id: existing_id.0.clone(),
            });
        }

        debug!("Tokenizer cache miss for name: {}", name);

        let lock = self
            .loading_locks
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();

        // Dropped after `_mutex_guard`: see `LoadingLockGuard`.
        let _lock_cleanup = LoadingLockGuard {
            locks: &self.loading_locks,
            key: name.to_string(),
        };
        let _mutex_guard = lock.lock_owned().await;

        // Re-check under the lock: another load may have published the name meanwhile
        if let Some(existing_id) = self.name_to_id.get(name) {
            debug!("Tokenizer loaded by another thread for name: {}", name);
            return Ok(LoadOutcome::AlreadyExists {
                id: existing_id.0.clone(),
            });
        }

        info!("Loading tokenizer '{}' from source: {}", name, source);
        let (tokenizer, meta) = loader().await.map_err(LoadError::LoadFailed)?;

        let entry = TokenizerEntry {
            id: id.to_string(),
            name: name.to_string(),
            source: source.to_string(),
            tokenizer,
        };

        // Serialize final publication against `clear` and hold `name_to_id`'s shard write lock
        // across both writes so `name_to_id` never references a missing or overwritten UUID.
        {
            let _publish = self.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
            match self.name_to_id.entry(name.to_string()) {
                Entry::Occupied(existing) => {
                    return Ok(LoadOutcome::AlreadyExists {
                        id: existing.get().0.clone(),
                    });
                }
                Entry::Vacant(vacant) => {
                    self.tokenizers.insert(id.to_string(), entry);
                    vacant.insert((id.to_string(), meta));
                }
            }
        }

        info!(
            "Successfully registered tokenizer '{}' with id: {}",
            name, id
        );

        Ok(LoadOutcome::Loaded { id: id.to_string() })
    }

    #[cfg(test)]
    pub fn register(
        &self,
        id: &str,
        name: &str,
        source: &str,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Option<String> {
        let _publish = self.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
        match self.name_to_id.entry(name.to_string()) {
            Entry::Occupied(_) => {
                debug!(
                    "Tokenizer already exists for name: {}, skipping registration",
                    name
                );
                None
            }
            Entry::Vacant(name_entry) => {
                let entry = TokenizerEntry {
                    id: id.to_string(),
                    name: name.to_string(),
                    source: source.to_string(),
                    tokenizer,
                };

                info!("Registering tokenizer '{}' with id: {}", name, id);
                self.tokenizers.insert(id.to_string(), entry);
                name_entry.insert((id.to_string(), None));
                Some(id.to_string())
            }
        }
    }

    pub fn get_by_id(&self, id: &str) -> Option<TokenizerEntry> {
        self.tokenizers.get(id).map(|e| e.clone())
    }

    pub fn get_by_name(&self, name: &str) -> Option<TokenizerEntry> {
        self.name_to_id
            .get(name)
            .and_then(|s| self.tokenizers.get(s.0.as_str()).map(|e| e.clone()))
    }

    /// Resolve attached metadata `T` in one shard read by name, or fall back to the entry.
    pub fn get_meta_or_entry<T: Send + Sync + 'static>(
        &self,
        key: &str,
    ) -> Option<Result<Arc<T>, TokenizerEntry>> {
        let cast = |m: &Option<Meta>| m.as_ref().and_then(|a| Arc::clone(a).downcast::<T>().ok());
        if let Some(s) = self.name_to_id.get(key) {
            return cast(&s.1)
                .map(Ok)
                .or_else(|| self.tokenizers.get(&s.0).map(|e| Err(e.clone())));
        }
        let e = self.tokenizers.get(key)?.clone();
        let s = self.name_to_id.get(&e.name)?;
        if s.0 != e.id {
            return None;
        }
        Some(cast(&s.1).ok_or(e))
    }

    /// Get a tokenizer, trying the name first, then the ID
    pub fn get(&self, name_or_id: &str) -> Option<Arc<dyn Tokenizer>> {
        let by_name = self.name_to_id.get(name_or_id).and_then(|s| {
            self.tokenizers
                .get(s.0.as_str())
                .map(|e| Arc::clone(&e.tokenizer))
        });
        by_name.or_else(|| {
            self.tokenizers
                .get(name_or_id)
                .map(|e| Arc::clone(&e.tokenizer))
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.name_to_id.contains_key(name)
    }

    pub fn contains_id(&self, id: &str) -> bool {
        self.tokenizers.contains_key(id)
    }

    pub fn len(&self) -> usize {
        self.tokenizers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokenizers.is_empty()
    }

    /// List all registered tokenizers, sorted by name.
    pub fn list(&self) -> Vec<TokenizerEntry> {
        let mut entries: Vec<TokenizerEntry> =
            self.tokenizers.iter().map(|e| e.value().clone()).collect();
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        entries
    }

    /// Remove a tokenizer by ID; returns the entry if it was taken
    ///
    /// Through the name's publication, as [`Self::remove_if_id`], while the name maps to this
    /// ID: the name goes first, then the entry. An entry whose name is published under another
    /// ID (a removal by name between its two steps, or two loads of the name that once ran
    /// together) goes by its ID alone, and the name stays that other entry's. That publication
    /// is held read-locked through the removal, so a removal of the other entry by name or a
    /// put-back of this one under its ID waits on it, and no name is left mapping to a removed
    /// entry. An entry `load` has stored and not yet published is not taken, so a name never
    /// outlives its entry.
    pub fn remove_by_id(&self, id: &str) -> Option<TokenizerEntry> {
        let name = self.tokenizers.get(id)?.name.clone();
        if let Some(entry) = self.remove_if_id(&name, id) {
            return Some(entry);
        }
        // `published` holds the name's shard read-locked until the removal below is done:
        // name first, then entry, the order `get` and `register` nest in too.
        let published = self.name_to_id.get(&name)?;
        if published.0.as_str() == id {
            return None;
        }
        self.tokenizers.remove(id).map(|(_, entry)| entry)
    }

    /// Remove the tokenizer under `name` when it is the entry with `id`
    ///
    /// For a removal that read the entry under its name and acts later: the name is taken
    /// first, and only while it maps to `id`, then the entry under `id`. An entry `load` has
    /// stored and not yet published (no name yet) is left alone, as is one that replaced the
    /// inspected entry under the name (another ID). A name never outlives the entry it maps to.
    /// Returns the entry if it was taken.
    pub fn remove_if_id(&self, name: &str, id: &str) -> Option<TokenizerEntry> {
        self.remove_if_id_with_meta(name, id).map(|(e, _)| e)
    }

    /// Like [`Self::remove_if_id`], also returning any attached caller metadata.
    pub fn remove_if_id_with_meta(
        &self,
        name: &str,
        id: &str,
    ) -> Option<(TokenizerEntry, Option<Meta>)> {
        let (_, (_, meta)) = self.name_to_id.remove_if(name, |_, (p, _)| p == id)?;
        self.tokenizers.remove(id).map(|(_, e)| (e, meta))
    }

    /// Remove a tokenizer by name; returns the entry if it was present.
    pub fn remove(&self, name: &str) -> Option<TokenizerEntry> {
        if let Some((_, (id, _))) = self.name_to_id.remove(name) {
            self.tokenizers.remove(&id).map(|(_, e)| e)
        } else {
            None
        }
    }

    pub fn clear(&self) {
        let _publish = self.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.name_to_id.clear();
        self.tokenizers.clear();
        self.loading_locks.clear();
    }
}

impl Default for TokenizerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tokio::spawn is fine in unit tests that await all handles"
)]
mod tests {
    use std::{
        future::Future,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        task::{Context, Waker},
        time::Duration,
    };

    use dashmap::try_result::TryResult;
    use tokio::{sync::oneshot, time::sleep};

    use crate::{mock::MockTokenizer, traits::Tokenizer, LoadError, TokenizerRegistry};

    #[tokio::test]
    async fn test_basic_operations() {
        let registry = TokenizerRegistry::new();

        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert!(!registry.contains("model1"));

        let id = TokenizerRegistry::generate_id();
        let outcome = registry
            .load(&id, "model1", "path/to/model", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        assert!(outcome.is_newly_loaded());
        assert_eq!(outcome.id(), id);

        assert!(!registry.is_empty());
        assert_eq!(registry.len(), 1);
        assert!(registry.contains("model1"));
        assert!(registry.contains_id(&id));

        let entry = registry.get_by_name("model1").unwrap();
        assert_eq!(entry.id, id);
        assert_eq!(entry.name, "model1");
        assert_eq!(entry.source, "path/to/model");

        let removed = registry.remove_by_id(&id);
        assert!(removed.is_some());
        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn test_load_returns_already_exists() {
        let registry = TokenizerRegistry::new();
        let id1 = TokenizerRegistry::generate_id();
        let id2 = TokenizerRegistry::generate_id();

        let outcome1 = registry
            .load(&id1, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        assert!(outcome1.is_newly_loaded());
        assert_eq!(outcome1.id(), id1);

        let outcome2 = registry
            .load(&id2, "model1", "source2", || async {
                panic!("Loader should not be called for duplicate name");
            })
            .await
            .unwrap();
        assert!(!outcome2.is_newly_loaded());
        assert_eq!(outcome2.id(), id1); // Returns the original ID, not id2

        assert_eq!(registry.len(), 1);

        let entry = registry.get_by_name("model1").unwrap();
        assert_eq!(entry.source, "source1");
    }

    #[tokio::test]
    async fn test_load_validation() {
        let registry = TokenizerRegistry::new();
        let id = TokenizerRegistry::generate_id();

        let result = registry
            .load(&id, "", "source", || async {
                panic!("Loader should not be called for invalid input");
            })
            .await;
        assert!(matches!(result, Err(LoadError::EmptyName)));

        let result = registry
            .load(&id, "model", "", || async {
                panic!("Loader should not be called for invalid input");
            })
            .await;
        assert!(matches!(result, Err(LoadError::EmptySource)));

        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn test_load_prevents_duplicate_loading() {
        let registry = Arc::new(TokenizerRegistry::new());
        let load_count = Arc::new(AtomicUsize::new(0));

        let mut handles = vec![];
        for i in 0..10 {
            let registry = registry.clone();
            let load_count = load_count.clone();
            let id = format!("id-{i}");
            let handle = tokio::spawn(async move {
                registry
                    .load(&id, "model1", "source", || async {
                        sleep(Duration::from_millis(10)).await;
                        load_count.fetch_add(1, Ordering::SeqCst);
                        Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                    })
                    .await
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.await.unwrap().unwrap();
        }

        assert_eq!(
            load_count.load(Ordering::SeqCst),
            1,
            "Tokenizer should be loaded exactly once despite concurrent requests"
        );
        assert_eq!(registry.len(), 1);
    }

    #[tokio::test]
    async fn test_multiple_models() {
        let registry = TokenizerRegistry::new();

        for i in 1..=5 {
            let model_name = format!("model{i}");
            let id = TokenizerRegistry::generate_id();
            registry
                .load(&id, &model_name, "source", || async {
                    Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                })
                .await
                .unwrap();
        }

        assert_eq!(registry.len(), 5);
        assert!(registry.contains("model1"));
        assert!(registry.contains("model5"));
        assert!(!registry.contains("model6"));

        let entries = registry.list();
        assert_eq!(entries.len(), 5);
        assert!(entries.iter().any(|e| e.name == "model1"));

        registry.clear();
        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn test_load_failure() {
        let registry = TokenizerRegistry::new();
        let id = TokenizerRegistry::generate_id();

        let result = registry
            .load(&id, "failing_model", "source", || async {
                Err("Load failed".to_string())
            })
            .await;

        assert!(result.is_err());
        assert!(!registry.contains("failing_model"));
        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn test_get_by_name_and_id() {
        let registry = TokenizerRegistry::new();
        let id = TokenizerRegistry::generate_id();

        registry
            .load(&id, "my-model", "hf/model", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        let by_name = registry.get_by_name("my-model");
        assert!(by_name.is_some());
        assert_eq!(by_name.as_ref().unwrap().id, id);

        let by_id = registry.get_by_id(&id);
        assert!(by_id.is_some());
        assert_eq!(by_id.as_ref().unwrap().name, "my-model");

        assert!(registry.get("my-model").is_some());
        assert!(registry.get(&id).is_some());
    }

    #[tokio::test]
    async fn test_register_only_if_absent() {
        let registry = TokenizerRegistry::new();
        let id1 = TokenizerRegistry::generate_id();
        let id2 = TokenizerRegistry::generate_id();
        let tokenizer1 = Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>;
        let tokenizer2 = Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>;

        let result1 = registry.register(&id1, "model1", "source1", tokenizer1.clone());
        assert!(result1.is_some());
        assert_eq!(registry.len(), 1);

        let result2 = registry.register(&id2, "model1", "source2", tokenizer2.clone());
        assert!(result2.is_none());
        assert_eq!(registry.len(), 1);

        let entry = registry.get_by_name("model1").unwrap();
        assert_eq!(entry.id, id1);
        assert_eq!(entry.source, "source1");

        let id3 = TokenizerRegistry::generate_id();
        let result3 = registry.register(&id3, "model2", "source2", tokenizer2);
        assert!(result3.is_some());
        assert_eq!(registry.len(), 2);
    }

    #[tokio::test]
    async fn test_loading_lock_cleanup_on_panic() {
        let registry = Arc::new(TokenizerRegistry::new());

        let registry_clone = registry.clone();
        let handle = tokio::spawn(async move {
            registry_clone
                .load(
                    &TokenizerRegistry::generate_id(),
                    "panic-model",
                    "source",
                    || async {
                        panic!("Simulated panic during tokenizer loading");
                    },
                )
                .await
        });

        let result = handle.await;
        assert!(result.is_err(), "Task should have panicked");

        let id = TokenizerRegistry::generate_id();
        let outcome = registry
            .load(&id, "panic-model", "source", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await;

        assert!(outcome.is_ok(), "Load should succeed after panic cleanup");
        assert!(outcome.unwrap().is_newly_loaded());
        assert_eq!(registry.len(), 1);
        assert!(registry.contains("panic-model"));
    }

    #[tokio::test]
    async fn test_loading_lock_cleanup_on_early_return() {
        let registry = Arc::new(TokenizerRegistry::new());

        let id1 = TokenizerRegistry::generate_id();
        registry
            .load(&id1, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        let id2 = TokenizerRegistry::generate_id();
        let outcome = registry
            .load(&id2, "model2", "source2", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        assert!(outcome.is_newly_loaded());
        assert_eq!(registry.len(), 2);

        let id3 = TokenizerRegistry::generate_id();
        let outcome = registry
            .load(&id3, "model1", "source1", || async {
                panic!("Loader should not be called for existing model");
            })
            .await
            .unwrap();

        assert!(!outcome.is_newly_loaded());
        assert_eq!(outcome.id(), id1); // Returns original ID
    }

    #[tokio::test]
    async fn test_remove_if_id() {
        let registry = TokenizerRegistry::new();
        let id = TokenizerRegistry::generate_id();
        registry
            .load(&id, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        let other = TokenizerRegistry::generate_id();
        assert!(registry.remove_if_id("model1", &other).is_none());
        assert_eq!(registry.get_by_name("model1").unwrap().id, id);

        let removed = registry.remove_if_id("model1", &id).unwrap();
        assert_eq!(removed.id, id);
        assert!(!registry.contains("model1"));
        assert!(!registry.contains_id(&id));
        assert!(registry.is_empty());
        assert!(registry.remove_if_id("model1", &id).is_none());
    }

    /// `load` stores the entry, then publishes its name: a removal that took the stored entry
    /// between the writes would leave the name mapping to nothing, so the removal by name and ID
    /// takes nothing until the name is published.
    #[tokio::test]
    async fn test_remove_if_id_leaves_an_entry_not_yet_published() {
        let registry = TokenizerRegistry::new();
        let id = TokenizerRegistry::generate_id();
        registry
            .load(&id, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        // The registry as `load` leaves it between its two writes.
        let (_, published) = registry.name_to_id.remove("model1").unwrap();

        assert!(registry.remove_if_id("model1", &id).is_none());
        assert!(registry.contains_id(&id), "the stored entry is not taken");

        // The publish lands whole.
        registry.name_to_id.insert("model1".to_string(), published);
        assert_eq!(registry.get_by_name("model1").unwrap().id, id);
        assert_eq!(registry.remove_if_id("model1", &id).unwrap().id, id);
        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn test_remove_by_id_leaves_a_replacements_name() {
        let registry = TokenizerRegistry::new();
        let old = TokenizerRegistry::generate_id();
        registry
            .load(&old, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        registry.name_to_id.remove("model1").unwrap();
        let replacement = TokenizerRegistry::generate_id();
        registry
            .load(&replacement, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        assert!(registry.contains_id(&old));

        assert_eq!(registry.remove_by_id(&old).unwrap().id, old);
        assert!(!registry.contains_id(&old));
        assert_eq!(
            registry.get_by_name("model1").unwrap().id,
            replacement,
            "the replacement keeps its name"
        );
        assert_eq!(registry.remove_by_id(&replacement).unwrap().id, replacement);
        assert!(registry.is_empty());
    }

    /// A removal by ID between `load`'s two writes takes nothing, so the publish lands whole
    /// and the next removal takes the entry.
    #[tokio::test]
    async fn test_remove_by_id_leaves_an_entry_not_yet_published() {
        let registry = TokenizerRegistry::new();
        let id = TokenizerRegistry::generate_id();
        registry
            .load(&id, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        // The registry as `load` leaves it between its two writes.
        let (_, published) = registry.name_to_id.remove("model1").unwrap();

        assert!(registry.remove_by_id(&id).is_none());
        assert!(registry.contains_id(&id), "the stored entry is not taken");

        // The publish lands whole, and the removal takes the entry then.
        registry.name_to_id.insert("model1".to_string(), published);
        assert_eq!(registry.remove_by_id(&id).unwrap().id, id);
        assert!(registry.is_empty());
    }

    /// Yields until the per-name lock under `name` has `clones` strong references (the map's
    /// included): the count the guard reads on drop.
    async fn wait_for_lock_clones(registry: &TokenizerRegistry, name: &str, clones: usize) {
        for _ in 0..10_000 {
            let count = registry
                .loading_locks
                .get(name)
                .map(|lock| Arc::strong_count(lock.value()));
            if count == Some(clones) {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("the lock under {name} never reached {clones} references");
    }

    #[tokio::test]
    async fn test_a_failed_loads_lock_stays_for_its_waiter() {
        let registry = Arc::new(TokenizerRegistry::new());

        let (a_started_tx, a_started_rx) = oneshot::channel();
        let (a_fail_tx, a_fail_rx) = oneshot::channel();
        let a = {
            let registry = registry.clone();
            tokio::spawn(async move {
                let id = TokenizerRegistry::generate_id();
                registry
                    .load(&id, "model1", "source1", || async move {
                        a_started_tx.send(()).unwrap();
                        a_fail_rx.await.unwrap();
                        Err::<Arc<dyn Tokenizer>, String>("the source is down".to_string())
                    })
                    .await
            })
        };
        a_started_rx.await.unwrap();

        let (b_started_tx, b_started_rx) = oneshot::channel();
        let (b_finish_tx, b_finish_rx) = oneshot::channel();
        let id_b = TokenizerRegistry::generate_id();
        let b = {
            let registry = registry.clone();
            let id_b = id_b.clone();
            tokio::spawn(async move {
                registry
                    .load(&id_b, "model1", "source1", || async move {
                        b_started_tx.send(()).unwrap();
                        b_finish_rx.await.unwrap();
                        Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                    })
                    .await
            })
        };
        wait_for_lock_clones(&registry, "model1", 3).await;

        a_fail_tx.send(()).unwrap();
        assert!(matches!(a.await.unwrap(), Err(LoadError::LoadFailed(_))));
        b_started_rx.await.unwrap();
        assert!(
            registry.loading_locks.contains_key("model1"),
            "the lock stays for the waiter"
        );

        let id_c = TokenizerRegistry::generate_id();
        let c = {
            let registry = registry.clone();
            let id_c = id_c.clone();
            tokio::spawn(async move {
                registry
                    .load(&id_c, "model1", "source1", || async {
                        panic!("the retry loads nothing: the waiter's load publishes first");
                    })
                    .await
            })
        };
        wait_for_lock_clones(&registry, "model1", 3).await;
        b_finish_tx.send(()).unwrap();
        assert!(b.await.unwrap().unwrap().is_newly_loaded());
        let outcome = c.await.unwrap().unwrap();
        assert!(!outcome.is_newly_loaded());
        assert_eq!(outcome.id(), id_b);

        assert_eq!(registry.len(), 1);
        assert_eq!(registry.get_by_name("model1").unwrap().id, id_b);
        assert!(!registry.contains_id(&id_c));
        assert!(
            registry.loading_locks.is_empty(),
            "the last load out removes the lock"
        );
    }

    #[tokio::test]
    async fn test_remove_by_id_holds_the_names_publication_through_the_removal() {
        let registry = Arc::new(TokenizerRegistry::new());
        let old = TokenizerRegistry::generate_id();
        registry
            .load(&old, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        registry.name_to_id.remove("model1").unwrap();
        let replacement = TokenizerRegistry::generate_id();
        registry
            .load(&replacement, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        let parked = registry.tokenizers.get(&old).unwrap();
        let removal = {
            let registry = registry.clone();
            let old = old.clone();
            tokio::task::spawn_blocking(move || registry.remove_by_id(&old))
        };
        // While it is parked, a write to the name's publication is refused twice running (a
        // millisecond apart, so the name-first step's passing write lock is not mistaken).
        let mut refused = 0;
        for _ in 0..5_000 {
            if matches!(registry.name_to_id.try_get_mut("model1"), TryResult::Locked) {
                refused += 1;
                if refused == 2 {
                    break;
                }
            } else {
                refused = 0;
            }
            sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(
            refused, 2,
            "the name's publication is not held through the removal"
        );
        drop(parked);
        assert_eq!(removal.await.unwrap().unwrap().id, old);
        assert!(!registry.contains_id(&old));
        assert_eq!(registry.get_by_name("model1").unwrap().id, replacement);
    }

    #[tokio::test]
    async fn test_a_waiter_cancelled_before_the_mutex_leaves_no_lock() {
        let registry = Arc::new(TokenizerRegistry::new());
        let (a_started_tx, a_started_rx) = oneshot::channel();
        let (a_finish_tx, a_finish_rx) = oneshot::channel();
        let a = {
            let registry = registry.clone();
            tokio::spawn(async move {
                let id = TokenizerRegistry::generate_id();
                registry
                    .load(&id, "model1", "source1", || async move {
                        a_started_tx.send(()).unwrap();
                        a_finish_rx.await.unwrap();
                        Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                    })
                    .await
            })
        };
        a_started_rx.await.unwrap();

        let id_b = TokenizerRegistry::generate_id();
        let mut b = Box::pin(registry.load(&id_b, "model1", "source1", || async {
            panic!("the cancelled waiter loads nothing");
        }));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(b.as_mut().poll(&mut cx).is_pending());
        wait_for_lock_clones(&registry, "model1", 3).await;

        a_finish_tx.send(()).unwrap();
        assert!(a.await.unwrap().unwrap().is_newly_loaded());
        assert!(
            registry.loading_locks.contains_key("model1"),
            "the lock stays for the waiter"
        );

        drop(b);
        assert!(
            registry.loading_locks.is_empty(),
            "the cancelled waiter removes the entry"
        );
        assert_eq!(registry.len(), 1);
    }

    #[tokio::test]
    async fn load_with_meta_publishes_atomically_and_every_removal_evicts_meta() {
        use tokio::sync::Notify;

        #[derive(Debug, PartialEq, Eq)]
        struct Bundle(&'static str);

        let registry = Arc::new(TokenizerRegistry::new());
        let entered = Arc::new(Notify::new());
        let proceed = Arc::new(Notify::new());
        let entered_in = Arc::clone(&entered);
        let proceed_in = Arc::clone(&proceed);
        let reg_in = Arc::clone(&registry);

        let bundle = Arc::new(Bundle("v1"));
        let weak_bundle = Arc::downgrade(&bundle);
        let load = tokio::spawn(async move {
            let meta: super::Meta = bundle;
            reg_in
                .load_with_meta("id-1", "m", "/src", || async move {
                    entered_in.notify_one();
                    proceed_in.notified().await;
                    Ok((
                        Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>,
                        Some(meta),
                    ))
                })
                .await
                .unwrap()
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("loader entered");
        assert!(registry.get_meta_or_entry::<Bundle>("m").is_none());
        proceed.notify_one();
        tokio::time::timeout(Duration::from_secs(5), load)
            .await
            .expect("load joined")
            .unwrap();

        assert_eq!(
            registry
                .get_meta_or_entry::<Bundle>("m")
                .unwrap()
                .ok()
                .unwrap()
                .0,
            "v1"
        );
        assert_eq!(
            registry
                .get_meta_or_entry::<Bundle>("id-1")
                .unwrap()
                .ok()
                .unwrap()
                .0,
            "v1"
        );

        assert!(registry.remove("m").is_some());
        assert!(registry.get_meta_or_entry::<Bundle>("m").is_none());
        assert!(weak_bundle.upgrade().is_none());

        for (id, mode) in [("id-2", 0), ("id-3", 1), ("id-4", 2)] {
            let b = Arc::new(Bundle("v"));
            let w = Arc::downgrade(&b);
            let m: super::Meta = b;
            registry
                .load_with_meta(id, "m", "/src", || async move {
                    Ok((
                        Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>,
                        Some(m),
                    ))
                })
                .await
                .unwrap();
            match mode {
                0 => assert!(registry.remove_by_id(id).is_some()),
                1 => {
                    let (_, meta) = registry.remove_if_id_with_meta("m", id).unwrap();
                    assert!(meta.unwrap().downcast::<Bundle>().is_ok());
                }
                _ => registry.clear(),
            }
            assert!(registry.get_meta_or_entry::<Bundle>("m").is_none());
            assert!(registry.get_meta_or_entry::<Bundle>(id).is_none());
            assert!(w.upgrade().is_none());
        }
    }

    #[tokio::test]
    async fn uuid_meta_lookup_returns_none_when_unpublished_or_removed() {
        #[derive(Debug, PartialEq, Eq)]
        struct Bundle(&'static str);

        let registry = TokenizerRegistry::new();
        let tok_a = Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>;

        // Pre-publication state (between tokenizers.insert and name_to_id.insert): must return None.
        registry.tokenizers.insert(
            "id-pre".to_string(),
            super::TokenizerEntry {
                id: "id-pre".to_string(),
                name: "m-pre".to_string(),
                source: "/src".to_string(),
                tokenizer: Arc::clone(&tok_a),
            },
        );
        assert!(registry.get_meta_or_entry::<Bundle>("id-pre").is_none());

        // Mid-removal state (name_to_id removed before tokenizers.remove): must return None.
        let meta: super::Meta = Arc::new(Bundle("a"));
        registry
            .load_with_meta("id-a", "m", "/src", || async move {
                Ok((Arc::clone(&tok_a), Some(meta)))
            })
            .await
            .unwrap();
        assert_eq!(
            registry
                .get_meta_or_entry::<Bundle>("id-a")
                .unwrap()
                .ok()
                .unwrap()
                .0,
            "a"
        );
        registry.name_to_id.remove("m").unwrap();
        assert!(registry.get_meta_or_entry::<Bundle>("id-a").is_none());

        // Superseded entry (name_to_id maps "m" to "id-b" while "id-a" stays in tokenizers): None.
        let meta_b: super::Meta = Arc::new(Bundle("b"));
        registry
            .load_with_meta("id-b", "m", "/src-b", || async move {
                Ok((
                    Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>,
                    Some(meta_b),
                ))
            })
            .await
            .unwrap();
        assert!(registry.get_meta_or_entry::<Bundle>("id-a").is_none());
        assert_eq!(
            registry
                .get_meta_or_entry::<Bundle>("id-b")
                .unwrap()
                .ok()
                .unwrap()
                .0,
            "b"
        );

        // Published entry without metadata (direct load) still returns Err(entry).
        registry
            .load("id-bare", "m-bare", "/src-bare", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        assert!(matches!(
            registry.get_meta_or_entry::<Bundle>("id-bare"),
            Some(Err(entry)) if entry.id == "id-bare"
        ));
    }

    #[tokio::test]
    async fn load_with_meta_and_clear_keep_both_indexes_in_agreement() {
        use std::sync::Barrier;

        use tokio::sync::Notify;

        #[derive(Debug, PartialEq, Eq)]
        struct Bundle(&'static str);

        // Case 1: clear() mid-load lets a second load win; the first must not overwrite or orphan.
        let registry = Arc::new(TokenizerRegistry::new());
        let entered1 = Arc::new(Notify::new());
        let proceed1 = Arc::new(Notify::new());
        let entered1_in = Arc::clone(&entered1);
        let proceed1_in = Arc::clone(&proceed1);
        let reg1 = Arc::clone(&registry);
        let load1 = tokio::spawn(async move {
            let m: super::Meta = Arc::new(Bundle("v1"));
            reg1.load_with_meta("id-1", "m", "/src1", || async move {
                entered1_in.notify_one();
                proceed1_in.notified().await;
                Ok((
                    Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>,
                    Some(m),
                ))
            })
            .await
            .unwrap()
        });
        tokio::time::timeout(Duration::from_secs(5), entered1.notified())
            .await
            .expect("load1 entered");
        registry.clear();
        let m2: super::Meta = Arc::new(Bundle("v2"));
        registry
            .load_with_meta("id-2", "m", "/src2", || async move {
                Ok((
                    Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>,
                    Some(m2),
                ))
            })
            .await
            .unwrap();
        proceed1.notify_one();
        let outcome1 = tokio::time::timeout(Duration::from_secs(5), load1)
            .await
            .expect("load1 finished")
            .unwrap();
        assert!(!outcome1.is_newly_loaded());
        assert_eq!(outcome1.id(), "id-2");
        assert_eq!(registry.len(), 1);
        assert!(!registry.contains_id("id-1"));
        assert_eq!(registry.get_by_name("m").unwrap().id, "id-2");
        assert_eq!(
            registry
                .get_meta_or_entry::<Bundle>("m")
                .unwrap()
                .ok()
                .unwrap()
                .0,
            "v2"
        );

        // Case 2: barrier-synchronized load_with_meta vs clear() never leaves an orphan bundle.
        for i in 0..64 {
            let reg = Arc::new(TokenizerRegistry::new());
            let gate = Arc::new(Barrier::new(2));
            let reg_a = Arc::clone(&reg);
            let gate_a = Arc::clone(&gate);
            let id = format!("id-{i}");
            let id_a = id.clone();
            let loader = tokio::task::spawn_blocking(move || {
                let rt = tokio::runtime::Handle::current();
                let m: super::Meta = Arc::new(Bundle("race"));
                rt.block_on(reg_a.load_with_meta(&id_a, "m", "/src", || async move {
                    gate_a.wait();
                    Ok((
                        Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>,
                        Some(m),
                    ))
                }))
                .unwrap()
            });
            let reg_b = Arc::clone(&reg);
            let gate_b = Arc::clone(&gate);
            let clearer = tokio::task::spawn_blocking(move || {
                gate_b.wait();
                reg_b.clear();
            });
            tokio::time::timeout(Duration::from_secs(5), async {
                loader.await.unwrap();
                clearer.await.unwrap();
            })
            .await
            .expect("race iteration finished");
            let has_meta = reg.get_meta_or_entry::<Bundle>("m").is_some();
            let has_entry = reg.get_by_name("m").is_some();
            assert_eq!(
                has_meta, has_entry,
                "name_to_id and tokenizers disagreed after load vs clear (iteration {i})"
            );
            assert_eq!(has_entry, reg.contains_id(&id));
        }
    }
}
