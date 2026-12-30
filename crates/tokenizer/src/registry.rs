use std::sync::Arc;

use dashmap::{mapref::entry::Entry, DashMap};
use rustc_hash::FxBuildHasher;
use thiserror::Error;
use tokio::sync::Mutex;
use tracing::{debug, info};
use uuid::Uuid;

use crate::traits::Tokenizer;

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
    /// Secondary index: name -> UUID
    name_to_id: DashMap<String, String, FxBuildHasher>,
    chat_templates: DashMap<String, String, FxBuildHasher>,
    loading_locks: DashMap<String, Arc<Mutex<()>>>,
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
            chat_templates: DashMap::with_hasher(FxBuildHasher),
            loading_locks: DashMap::new(),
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
        self.load_or_replace(id, name, source, None, |_| false, loader)
            .await
            .map(|(outcome, _)| outcome)
    }

    /// Like [`Self::load`], replacing an existing entry once loaded when `should_replace` holds.
    /// `should_replace` may run while `name`'s index shard is write-locked, so it must not read or
    /// mutate this registry's names.
    pub async fn load_or_replace<Fut>(
        &self,
        id: &str,
        name: &str,
        source: &str,
        chat_template: Option<&str>,
        mut should_replace: impl FnMut(&TokenizerEntry) -> bool,
        loader: impl FnOnce() -> Fut,
    ) -> Result<(LoadOutcome, Option<String>), LoadError>
    where
        Fut: std::future::Future<Output = Result<Arc<dyn Tokenizer>, String>>,
    {
        if name.is_empty() {
            return Err(LoadError::EmptyName);
        }
        if source.is_empty() {
            return Err(LoadError::EmptySource);
        }

        // Fast path: already loaded by name
        if let Some(existing) = self.get_by_name(name).filter(|e| !should_replace(e)) {
            debug!("Tokenizer already registered for name: {}", name);
            return Ok((LoadOutcome::AlreadyExists { id: existing.id }, None));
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
        let replacing_id = match self.get_by_name(name) {
            Some(existing) if !should_replace(&existing) => {
                debug!("Tokenizer loaded by another thread for name: {}", name);
                return Ok((LoadOutcome::AlreadyExists { id: existing.id }, None));
            }
            existing => existing.map(|entry| entry.id),
        };

        info!("Loading tokenizer '{}' from source: {}", name, source);
        let result = loader().await;

        let tokenizer = result.map_err(LoadError::LoadFailed)?;

        let entry = TokenizerEntry {
            id: id.to_string(),
            name: name.to_string(),
            source: source.to_string(),
            tokenizer,
        };

        // Hold `name_to_id`'s shard lock across check, insert, and swap; if a replacement's target
        // was deleted while loading, cancel the swap instead of undoing the deletion.
        let name_entry = self.name_to_id.entry(name.to_string());
        let abort_id = match &name_entry {
            Entry::Occupied(occ) => self
                .get_by_id(occ.get())
                .filter(|e| !should_replace(e))
                .map(|e| e.id),
            Entry::Vacant(_) => replacing_id,
        };
        if let Some(existing_id) = abort_id {
            return Ok((LoadOutcome::AlreadyExists { id: existing_id }, None));
        }
        self.tokenizers.insert(id.to_string(), entry);
        if let Some(tpl) = chat_template {
            self.chat_templates.insert(id.to_owned(), tpl.to_owned());
        }
        let replaced_id = match name_entry {
            Entry::Occupied(mut occ) => Some(occ.insert(id.to_string())).filter(|old| old != id),
            Entry::Vacant(vacant) => {
                vacant.insert(id.to_string());
                None
            }
        };
        if let Some(ref old_id) = replaced_id {
            self.tokenizers.remove(old_id);
            self.chat_templates.remove(old_id);
        }

        info!(
            "Successfully registered tokenizer '{}' with id: {}",
            name, id
        );

        Ok((LoadOutcome::Loaded { id: id.to_string() }, replaced_id))
    }

    #[cfg(test)]
    pub fn register(
        &self,
        id: &str,
        name: &str,
        source: &str,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Option<String> {
        use dashmap::mapref::entry::Entry;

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
                name_entry.insert(id.to_string());
                Some(id.to_string())
            }
        }
    }

    pub fn chat_template(&self, id: &str) -> Option<String> {
        self.chat_templates.get(id).as_deref().cloned()
    }

    pub fn get_by_id(&self, id: &str) -> Option<TokenizerEntry> {
        self.tokenizers.get(id).map(|e| e.clone())
    }

    pub fn get_by_name(&self, name: &str) -> Option<TokenizerEntry> {
        self.name_to_id
            .get(name)
            .and_then(|id| self.tokenizers.get(id.as_str()).map(|e| e.clone()))
    }

    /// Get a tokenizer, trying the name first, then the ID
    pub fn get(&self, name_or_id: &str) -> Option<Arc<dyn Tokenizer>> {
        let by_name = self.name_to_id.get(name_or_id).and_then(|id| {
            self.tokenizers
                .get(id.as_str())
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
        if published.as_str() == id {
            return None;
        }
        self.chat_templates.remove(id);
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
        self.name_to_id
            .remove_if(name, |_, published| published == id)?;
        self.chat_templates.remove(id);
        self.tokenizers.remove(id).map(|(_, entry)| entry)
    }

    /// Remove a tokenizer by name; returns the entry if it was present.
    pub fn remove(&self, name: &str) -> Option<TokenizerEntry> {
        if let Some((_, id)) = self.name_to_id.remove(name) {
            self.chat_templates.remove(&id);
            self.tokenizers.remove(&id).map(|(_, e)| e)
        } else {
            None
        }
    }

    pub fn clear(&self) {
        self.tokenizers.clear();
        self.name_to_id.clear();
        self.chat_templates.clear();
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
    async fn load_or_replace_swaps_atomically_keeps_held_arc_and_cleans_up_template() {
        let registry = Arc::new(TokenizerRegistry::new());
        let id1 = TokenizerRegistry::generate_id();
        let (outcome1, replaced1) = registry
            .load_or_replace(
                &id1,
                "model1",
                "source1",
                Some("tpl1"),
                |_| false,
                || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
            )
            .await
            .unwrap();
        assert!(outcome1.is_newly_loaded());
        assert_eq!(replaced1, None);
        assert_eq!(registry.chat_template(&id1).as_deref(), Some("tpl1"));
        let held_arc = registry.get("model1").unwrap();

        let id2 = TokenizerRegistry::generate_id();
        let reg_inside = Arc::clone(&registry);
        let id1_inside = id1.clone();
        let (outcome2, replaced2) = registry
            .load_or_replace(
                &id2,
                "model1",
                "source2",
                Some("tpl2"),
                |_| true,
                || async move {
                    assert_eq!(reg_inside.get_by_name("model1").unwrap().id, id1_inside);
                    Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                },
            )
            .await
            .unwrap();
        assert_eq!(outcome2.id(), id2);
        assert!(outcome2.is_newly_loaded());
        assert_eq!(replaced2.as_deref(), Some(id1.as_str()));
        assert_eq!(registry.get_by_name("model1").unwrap().id, id2);
        assert_eq!(registry.chat_template(&id2).as_deref(), Some("tpl2"));
        assert_eq!(registry.chat_template(&id1), None);
        assert!(!registry.contains_id(&id1));
        assert_eq!(registry.len(), 1);
        assert!(held_arc.encode("hello", false).is_ok());

        let id3 = TokenizerRegistry::generate_id();
        let err = registry
            .load_or_replace(
                &id3,
                "model1",
                "source3",
                Some("tpl3"),
                |_| true,
                || async { Err("source3 failed".to_owned()) },
            )
            .await;
        assert!(err.is_err());
        assert_eq!(registry.get_by_name("model1").unwrap().id, id2);
        assert_eq!(registry.chat_template(&id2).as_deref(), Some("tpl2"));

        // Post-load rejection under `name_to_id`'s shard lock: predicate passes before loading
        // (fast path + lock re-check), then returns false after the loader runs.
        let id4 = TokenizerRegistry::generate_id();
        let checks = AtomicUsize::new(0);
        let loader_ran = Arc::new(AtomicUsize::new(0));
        let loader_ran_in = Arc::clone(&loader_ran);
        let (outcome4, replaced4) = registry
            .load_or_replace(
                &id4,
                "model1",
                "source4",
                Some("tpl4"),
                |_| checks.fetch_add(1, Ordering::SeqCst) < 2,
                || async move {
                    loader_ran_in.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                },
            )
            .await
            .unwrap();
        assert_eq!(loader_ran.load(Ordering::SeqCst), 1);
        assert!(!outcome4.is_newly_loaded());
        assert_eq!(outcome4.id(), id2);
        assert_eq!(replaced4, None);
        assert!(!registry.contains_id(&id4));
        assert_eq!(registry.chat_template(&id4), None);

        // Deleting the target while a replacement loads cancels the swap rather than undoing DELETE.
        let id5 = TokenizerRegistry::generate_id();
        let reg_del = Arc::clone(&registry);
        let id2_del = id2.clone();
        let (outcome5, replaced5) = registry
            .load_or_replace(
                &id5,
                "model1",
                "source5",
                Some("tpl5"),
                |_| true,
                || async move {
                    assert!(reg_del.remove_by_id(&id2_del).is_some());
                    Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                },
            )
            .await
            .unwrap();
        assert!(!outcome5.is_newly_loaded());
        assert_eq!(replaced5, None);
        assert!(!registry.contains("model1"));
        assert!(!registry.contains_id(&id5));
        assert_eq!(registry.chat_template(&id5), None);
    }
}
