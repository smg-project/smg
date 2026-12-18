//! Tokenizer registry for dynamic tokenizer loading.
//!
//! Thread-safe and deduplicated, for IGW mode: HTTP and gRPC routers share tokenizers
//! across workers.
//!
//! ## ID vs Name Lookup
//!
//! A tokenizer has two keys:
//! - **ID (UUID)**: generated at registration, immutable
//! - **Name**: user-provided, must be unique
//!
//! Lookup behavior:
//! - `get(key)`: tries name first, then ID
//! - `get_by_id(id)`: Exact ID match only
//! - `get_by_name(name)`: Exact name match only
//! - `remove(name)`: Removes by name
//! - `remove_by_id(id)`: Removes by ID
//! - `remove_if_id(name, id)`: Removes by name while the name maps to that ID

use std::sync::Arc;

use dashmap::{mapref::entry::Entry, DashMap};
use rustc_hash::FxBuildHasher;
use thiserror::Error;
use tokio::sync::Mutex;
use tracing::{debug, info};
use uuid::Uuid;

use crate::traits::Tokenizer;

/// Provenance of a registered tokenizer entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TokenizerProvenance {
    /// Startup, operator, or explicitly configured source; never superseded in place.
    #[default]
    Explicit,
    /// Worker-owned entry loaded from an inferred `model_id` fallback; an explicit load may
    /// supersede it under the per-name lock.
    WorkerInferred,
}

impl TokenizerProvenance {
    /// Returns whether an existing entry with this provenance is superseded by `incoming`.
    pub fn is_superseded_by(self, incoming: Self) -> bool {
        matches!((self, incoming), (Self::WorkerInferred, Self::Explicit))
    }
}

/// Outcome of a tokenizer load operation
#[derive(Debug, Clone)]
pub enum LoadOutcome {
    /// Newly loaded and registered
    Loaded { id: String },
    /// Newly loaded and superseded an existing worker-inferred entry
    Replaced { id: String, replaced_id: String },
    /// Already registered under the name; carries the existing ID
    AlreadyExists { id: String },
}

impl LoadOutcome {
    /// The ID, for any outcome
    pub fn id(&self) -> &str {
        match self {
            LoadOutcome::Loaded { id }
            | LoadOutcome::Replaced { id, .. }
            | LoadOutcome::AlreadyExists { id } => id,
        }
    }

    pub fn is_newly_loaded(&self) -> bool {
        matches!(
            self,
            LoadOutcome::Loaded { .. } | LoadOutcome::Replaced { .. }
        )
    }

    /// The ID of the superseded worker-inferred entry, if this load replaced one.
    pub fn replaced_id(&self) -> Option<&str> {
        match self {
            LoadOutcome::Replaced { replaced_id, .. } => Some(replaced_id.as_str()),
            LoadOutcome::Loaded { .. } | LoadOutcome::AlreadyExists { .. } => None,
        }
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

/// Metadata and tokenizer instance for a registered tokenizer
#[derive(Clone)]
pub struct TokenizerEntry {
    /// Unique identifier (UUID)
    pub id: String,
    /// User-provided name, unique in the registry
    pub name: String,
    /// Source path or HuggingFace model ID
    pub source: String,
    pub tokenizer: Arc<dyn Tokenizer>,
    /// Whether this entry came from an explicit source or a worker's inferred model ID
    pub provenance: TokenizerProvenance,
}

#[derive(Clone, Copy)]
struct LoadPolicy {
    provenance: TokenizerProvenance,
    allow_supersede: bool,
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
    /// Per-name loading locks, removed by [`LoadingLockGuard`]
    loading_locks: DashMap<String, Arc<Mutex<()>>>,
}

/// RAII guard that removes the loading lock entry on drop, on completion, early return,
/// cancellation or panic.
///
/// The entry stays while another load holds a reference to the lock, so a load that arrives
/// meanwhile (a failed load's retry) joins it instead of making a second lock: two loads of one
/// name never run together and publish two entries. The last load out removes the entry.
/// Declared before the mutex guard in [`TokenizerRegistry::load`], it drops after the mutex
/// guard and after the pending lock future of a cancelled waiter, so it counts once this load's
/// own reference is gone. `remove_if` and `entry` take the same shard lock, so no clone slips in
/// between the count and the removal.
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
        }
    }

    pub fn generate_id() -> String {
        Uuid::now_v7().to_string()
    }

    /// Load and register a tokenizer with explicit provenance
    ///
    /// Validates inputs and deduplicates by name; the per-name lock lets one load per name run.
    /// Supersedes an existing `TokenizerProvenance::WorkerInferred` entry under `name`.
    ///
    /// # Arguments
    /// * `id` - Pre-generated UUID (use `generate_id()` to create one)
    /// * `name` - User-provided name (used for deduplication, must not be empty)
    /// * `source` - Source path or HuggingFace model ID (must not be empty)
    /// * `loader` - Async function that loads the tokenizer
    ///
    /// # Returns
    /// `Loaded { id }` if newly loaded, `Replaced { id, replaced_id }` if an inferred worker
    /// entry was superseded, `AlreadyExists { id }` if the name was already registered with an
    /// explicit entry, or `Err(LoadError)` if validation or loading failed.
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
        self.load_with_provenance(id, name, source, TokenizerProvenance::Explicit, loader)
            .await
    }

    /// Load and register a tokenizer with explicit or worker-inferred provenance.
    ///
    /// An explicit load supersedes an existing `WorkerInferred` entry under the per-name lock.
    /// Explicit entries are never superseded, and an inferred load never supersedes an existing
    /// entry.
    pub async fn load_with_provenance<F, Fut>(
        &self,
        id: &str,
        name: &str,
        source: &str,
        provenance: TokenizerProvenance,
        loader: F,
    ) -> Result<LoadOutcome, LoadError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<dyn Tokenizer>, String>>,
    {
        self.load_inner(
            id,
            name,
            source,
            LoadPolicy {
                provenance,
                allow_supersede: true,
            },
            loader,
        )
        .await
    }

    /// Restore a previously removed entry under the per-name lock only when `name` is absent.
    ///
    /// Preserves the entry's provenance and never supersedes a fresh load that claimed `name`.
    pub async fn restore_if_absent(&self, entry: TokenizerEntry) -> Result<LoadOutcome, LoadError> {
        let TokenizerEntry {
            id,
            name,
            source,
            tokenizer,
            provenance,
        } = entry;
        self.load_inner(
            &id,
            &name,
            &source,
            LoadPolicy {
                provenance,
                allow_supersede: false,
            },
            || async move { Ok(tokenizer) },
        )
        .await
    }

    fn existing_unsuperseded_id(&self, name: &str, policy: LoadPolicy) -> Option<String> {
        let existing_id = self.name_to_id.get(name)?;
        if policy.allow_supersede
            && policy.provenance == TokenizerProvenance::Explicit
            && self
                .tokenizers
                .get(existing_id.as_str())
                .is_some_and(|entry| entry.provenance.is_superseded_by(policy.provenance))
        {
            return None;
        }
        Some(existing_id.clone())
    }

    async fn load_inner<F, Fut>(
        &self,
        id: &str,
        name: &str,
        source: &str,
        policy: LoadPolicy,
        loader: F,
    ) -> Result<LoadOutcome, LoadError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<dyn Tokenizer>, String>>,
    {
        if name.is_empty() {
            return Err(LoadError::EmptyName);
        }
        if source.is_empty() {
            return Err(LoadError::EmptySource);
        }

        // Fast path: already loaded by name and not superseded by this load
        if let Some(existing_id) = self.existing_unsuperseded_id(name, policy) {
            debug!("Tokenizer already registered for name: {}", name);
            return Ok(LoadOutcome::AlreadyExists { id: existing_id });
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
        // The mutex guard owns this load's reference to the lock.
        let _mutex_guard = lock.lock_owned().await;

        // Re-check under the lock: another load may have published the name meanwhile
        if let Some(existing_id) = self.existing_unsuperseded_id(name, policy) {
            debug!("Tokenizer loaded by another thread for name: {}", name);
            return Ok(LoadOutcome::AlreadyExists { id: existing_id });
        }

        info!("Loading tokenizer '{}' from source: {}", name, source);
        let tokenizer = loader().await.map_err(LoadError::LoadFailed)?;

        let entry = TokenizerEntry {
            id: id.to_string(),
            name: name.to_string(),
            source: source.to_string(),
            tokenizer,
            provenance: policy.provenance,
        };

        // Hold the name's shard write lock across storing the entry and updating `name_to_id`
        // (name before `tokenizers`, matching `register`, `get`, and `remove_by_id`), so a
        // racing `remove_by_id(id)` waits on the name lock instead of deleting `id` as an orphan.
        let replaced_id = match self.name_to_id.entry(name.to_string()) {
            Entry::Occupied(mut occupied) => {
                self.tokenizers.insert(id.to_string(), entry);
                Some(occupied.insert(id.to_string())).filter(|old| old != id)
            }
            Entry::Vacant(vacant) => {
                self.tokenizers.insert(id.to_string(), entry);
                vacant.insert(id.to_string());
                None
            }
        };
        if let Some(old_id) = replaced_id {
            self.tokenizers.remove(&old_id);
            info!(
                "Replaced inferred tokenizer '{}' (old id: {}, new id: {})",
                name, old_id, id
            );
            return Ok(LoadOutcome::Replaced {
                id: id.to_string(),
                replaced_id: old_id,
            });
        }

        info!(
            "Successfully registered tokenizer '{}' with id: {}",
            name, id
        );

        Ok(LoadOutcome::Loaded { id: id.to_string() })
    }

    /// Register a preloaded tokenizer with a pre-generated ID
    ///
    /// Atomically inserts it only if no tokenizer has the same name. Returns `Some(id)` if
    /// registered, `None` if the name already existed. For tests; production code uses `load()`.
    #[cfg(test)]
    pub fn register(
        &self,
        id: &str,
        name: &str,
        source: &str,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Option<String> {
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
                    provenance: TokenizerProvenance::Explicit,
                };

                info!("Registering tokenizer '{}' with id: {}", name, id);
                self.tokenizers.insert(id.to_string(), entry);
                name_entry.insert(id.to_string());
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

    /// Provenance of the entry currently registered under `name`, in O(1) time.
    pub fn provenance_of(&self, name: &str) -> Option<TokenizerProvenance> {
        self.name_to_id
            .get(name)
            .and_then(|id| self.tokenizers.get(id.as_str()).map(|e| e.provenance))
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

    /// List all registered tokenizers, sorted by name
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
    /// entry. `load` holds the name's shard write-locked across storing the entry and updating its
    /// publication (so a racing `remove_by_id` waits for the swap rather than taking a superseding
    /// entry as an orphan), and an entry stored with no published name is not taken, so a name
    /// never outlives its entry.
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
        self.tokenizers.remove(id).map(|(_, entry)| entry)
    }

    /// Remove the tokenizer under `name` when it is the entry with `id`
    ///
    /// For a removal that read the entry under its name and acts later: the name is taken
    /// first, and only while it maps to `id`, then the entry under `id`. An entry with no
    /// published name (such as one mid-removal by `remove`) is left alone, as is one that
    /// replaced the inspected entry under the name (another ID). A racing `load` holds the
    /// name's shard across both writes, so `remove_if_id` waits for publication. A name never
    /// outlives the entry it maps to. Returns the entry if it was taken.
    pub fn remove_if_id(&self, name: &str, id: &str) -> Option<TokenizerEntry> {
        self.name_to_id
            .remove_if(name, |_, published| published == id)?;
        self.tokenizers.remove(id).map(|(_, entry)| entry)
    }

    /// Remove a tokenizer by name; returns the entry if it was present
    pub fn remove(&self, name: &str) -> Option<TokenizerEntry> {
        if let Some((_, id)) = self.name_to_id.remove(name) {
            self.tokenizers.remove(&id).map(|(_, e)| e)
        } else {
            None
        }
    }

    pub fn clear(&self) {
        self.tokenizers.clear();
        self.name_to_id.clear();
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

    use crate::{
        mock::MockTokenizer, traits::Tokenizer, LoadError, LoadOutcome, TokenizerProvenance,
        TokenizerRegistry,
    };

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
                        // Slow loader, so the tasks overlap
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

        // The guard removed the loading lock: a second load must not deadlock on a stale one.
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

        // The loader is not called for a name that is already registered.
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

    /// A removal by name and ID, for one that read the entry under its name and acts later:
    /// another ID takes nothing; the ID read goes with its name.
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

    /// A removal by name and ID while the name mapping is absent (for example between `remove`'s
    /// two writes, name first and then entry) leaves the stored entry alone until a name mapping
    /// is present.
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
        // The registry with `name_to_id` cleared before the `tokenizers` entry is removed
        // (as between `remove`'s two writes).
        let (_, published) = registry.name_to_id.remove("model1").unwrap();

        assert!(registry.remove_if_id("model1", &id).is_none());
        assert!(registry.contains_id(&id), "the stored entry is not taken");

        // With the name mapping present again, `remove_if_id` takes the entry.
        registry.name_to_id.insert("model1".to_string(), published);
        assert_eq!(registry.get_by_name("model1").unwrap().id, id);
        assert_eq!(registry.remove_if_id("model1", &id).unwrap().id, id);
        assert!(registry.is_empty());
    }

    /// A removal by ID of an entry whose name is published under another ID takes the entry
    /// alone; the name keeps mapping to the replacement.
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
        // A release between its two steps (name taken, entry still stored), then a load
        // publishes a replacement.
        registry.name_to_id.remove("model1").unwrap();
        let replacement = TokenizerRegistry::generate_id();
        registry
            .load(&replacement, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        assert!(registry.contains_id(&old));

        // Takes the old entry alone; the name stays the replacement's.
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

    /// A removal by ID while the name mapping is absent (for example between `remove`'s two
    /// writes, name first and then entry) leaves the stored entry alone; once a name mapping is
    /// present, `remove_by_id` takes the entry.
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
        // The registry with `name_to_id` cleared before the `tokenizers` entry is removed
        // (as between `remove`'s two writes).
        let (_, published) = registry.name_to_id.remove("model1").unwrap();

        assert!(registry.remove_by_id(&id).is_none());
        assert!(registry.contains_id(&id), "the stored entry is not taken");

        // With the name mapping present again, `remove_by_id` takes the entry.
        registry.name_to_id.insert("model1".to_string(), published);
        assert_eq!(registry.remove_by_id(&id).unwrap().id, id);
        assert!(registry.is_empty());
    }

    /// On a supersede, `load_with_provenance` holds the name's shard write lock across storing the
    /// new entry so `remove_by_id(new_id)` waits on the name lock instead of deleting it as an
    /// orphan while the name still points at the old ID.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_supersede_holds_names_publication_before_storing_new_entry() {
        let registry = Arc::new(TokenizerRegistry::new());
        let old_id = TokenizerRegistry::generate_id();
        registry
            .load_with_provenance(
                &old_id,
                "model1",
                "inferred",
                TokenizerProvenance::WorkerInferred,
                || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
            )
            .await
            .unwrap();

        // Hold `old_id`'s `tokenizers` shard read-locked and pick a `new_id` on the same shard so
        // `tokenizers.insert(new_id, entry)` parks deterministically until `parked` drops.
        let parked = registry.tokenizers.get(&old_id).unwrap();
        let new_id = loop {
            let candidate = TokenizerRegistry::generate_id();
            if candidate != old_id
                && matches!(
                    registry.tokenizers.try_get_mut(&candidate),
                    TryResult::Locked
                )
            {
                break candidate;
            }
        };

        let (loaded_tx, loaded_rx) = oneshot::channel();
        let (publish_tx, publish_rx) = oneshot::channel();
        let supersede = {
            let registry = Arc::clone(&registry);
            let new_id = new_id.clone();
            tokio::spawn(async move {
                registry
                    .load_with_provenance(
                        &new_id,
                        "model1",
                        "explicit",
                        TokenizerProvenance::Explicit,
                        || async move {
                            loaded_tx.send(()).unwrap();
                            publish_rx.await.unwrap();
                            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                        },
                    )
                    .await
            })
        };
        loaded_rx.await.unwrap();
        publish_tx.send(()).unwrap();

        // While `tokenizers.insert` is parked, the name's shard must already be write-locked
        // (twice running, a millisecond apart, matching the orphan-removal lock test below).
        let mut locked = 0;
        for _ in 0..500 {
            if matches!(registry.name_to_id.try_get_mut("model1"), TryResult::Locked) {
                locked += 1;
                if locked == 2 {
                    break;
                }
            } else {
                locked = 0;
            }
            sleep(Duration::from_millis(1)).await;
        }
        drop(parked);
        let outcome = supersede.await.unwrap().unwrap();
        assert_eq!(
            locked, 2,
            "supersede must hold the name's shard lock while storing the new entry"
        );
        assert_eq!(outcome.id(), new_id);
        assert_eq!(outcome.replaced_id(), Some(old_id.as_str()));
        assert_eq!(registry.get_by_name("model1").unwrap().id, new_id);
        assert!(!registry.contains_id(&old_id));
    }

    /// Racing `remove_by_id(new_id)` against a supersede never leaves a name pointing at a
    /// deleted entry (`contains(name) && get_by_name(name).is_none()`).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_remove_by_id_racing_supersede_leaves_no_dangling_name() {
        for _ in 0..100 {
            let registry = Arc::new(TokenizerRegistry::new());
            let old_id = TokenizerRegistry::generate_id();
            registry
                .load_with_provenance(
                    &old_id,
                    "model1",
                    "inferred",
                    TokenizerProvenance::WorkerInferred,
                    || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
                )
                .await
                .unwrap();

            let new_id = TokenizerRegistry::generate_id();
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let remover = {
                let registry = Arc::clone(&registry);
                let new_id = new_id.clone();
                let barrier = Arc::clone(&barrier);
                tokio::task::spawn_blocking(move || {
                    barrier.wait();
                    for _ in 0..256 {
                        if let Some(entry) = registry.remove_by_id(&new_id) {
                            return Some(entry.id);
                        }
                    }
                    None
                })
            };
            let supersede = {
                let registry = Arc::clone(&registry);
                let new_id = new_id.clone();
                let barrier = Arc::clone(&barrier);
                tokio::spawn(async move {
                    registry
                        .load_with_provenance(
                            &new_id,
                            "model1",
                            "explicit",
                            TokenizerProvenance::Explicit,
                            || async move {
                                barrier.wait();
                                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                            },
                        )
                        .await
                        .unwrap()
                })
            };

            let _ = supersede.await.unwrap();
            let removed = remover.await.unwrap();
            if registry.contains("model1") {
                assert!(
                    registry.get_by_name("model1").is_some(),
                    "name must never outlive its entry (removed={removed:?})"
                );
            }
            if removed.is_some() {
                assert!(!registry.contains("model1"));
                assert!(registry.is_empty());
            }
        }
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

    /// A failed load's lock stays for its waiter and the retry joins it: one entry, no lock
    /// left. A guard that removed the lock under a waiter let the retry load beside it.
    #[tokio::test]
    async fn test_a_failed_loads_lock_stays_for_its_waiter() {
        let registry = Arc::new(TokenizerRegistry::new());

        // A holds the lock inside its loader until told to fail.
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

        // B waits on A's lock.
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

        // A fails: the lock stays for B, which loads next.
        a_fail_tx.send(()).unwrap();
        assert!(matches!(a.await.unwrap(), Err(LoadError::LoadFailed(_))));
        b_started_rx.await.unwrap();
        assert!(
            registry.loading_locks.contains_key("model1"),
            "the lock stays for the waiter"
        );

        // C, A's retry, arrives while B loads: it joins B's lock and answers
        // with B's entry once B has published.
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

    /// A removal by ID of an entry whose name is published under another ID holds that
    /// publication read-locked through the removal: parked at its write, it keeps writes to the
    /// name refused.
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
        // A release between its two steps, then a replacement published.
        registry.name_to_id.remove("model1").unwrap();
        let replacement = TokenizerRegistry::generate_id();
        registry
            .load(&replacement, "model1", "source1", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        // The old entry's shard held read: the removal parks at its write.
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

    /// A waiter cancelled before it takes the mutex (a registration step that times out) leaves
    /// no lock behind: the last load out, whichever it is, removes the entry.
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

        // B, polled once by hand: it clones the lock and waits on the mutex.
        let id_b = TokenizerRegistry::generate_id();
        let mut b = Box::pin(registry.load(&id_b, "model1", "source1", || async {
            panic!("the cancelled waiter loads nothing");
        }));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(b.as_mut().poll(&mut cx).is_pending());
        wait_for_lock_clones(&registry, "model1", 3).await;

        // A publishes and leaves: the entry stays for the waiter.
        a_finish_tx.send(()).unwrap();
        assert!(a.await.unwrap().unwrap().is_newly_loaded());
        assert!(
            registry.loading_locks.contains_key("model1"),
            "the lock stays for the waiter"
        );

        // B is dropped before it is polled again: the last load out.
        drop(b);
        assert!(
            registry.loading_locks.is_empty(),
            "the cancelled waiter removes the entry"
        );
        assert_eq!(registry.len(), 1);
    }

    #[tokio::test]
    async fn test_explicit_load_supersedes_worker_inferred_entry() {
        let registry = TokenizerRegistry::new();
        let inferred_id = TokenizerRegistry::generate_id();
        let inferred_tok = Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>;

        let first = registry
            .load_with_provenance(
                &inferred_id,
                "model1",
                "inferred-source",
                TokenizerProvenance::WorkerInferred,
                || {
                    let tok = Arc::clone(&inferred_tok);
                    async move { Ok(tok) }
                },
            )
            .await
            .unwrap();
        assert!(matches!(first, LoadOutcome::Loaded { ref id } if id == &inferred_id));
        assert_eq!(
            registry.provenance_of("model1"),
            Some(TokenizerProvenance::WorkerInferred)
        );

        let in_flight = registry.get("model1").unwrap();
        assert!(Arc::ptr_eq(&in_flight, &inferred_tok));

        let explicit_id = TokenizerRegistry::generate_id();
        let explicit_tok = Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>;
        let second = registry
            .load_with_provenance(
                &explicit_id,
                "model1",
                "explicit-source",
                TokenizerProvenance::Explicit,
                || {
                    let tok = Arc::clone(&explicit_tok);
                    async move { Ok(tok) }
                },
            )
            .await
            .unwrap();
        assert!(second.is_newly_loaded());
        assert_eq!(second.id(), explicit_id);
        assert_eq!(second.replaced_id(), Some(inferred_id.as_str()));
        assert_eq!(
            registry.provenance_of("model1"),
            Some(TokenizerProvenance::Explicit)
        );

        let entry = registry.get_by_name("model1").unwrap();
        assert_eq!(entry.id, explicit_id);
        assert_eq!(entry.source, "explicit-source");
        assert_eq!(entry.provenance, TokenizerProvenance::Explicit);
        assert!(Arc::ptr_eq(&entry.tokenizer, &explicit_tok));
        assert_eq!(registry.len(), 1);
        assert!(!registry.contains_id(&inferred_id));

        // In-flight handle acquired before replacement keeps encoding cleanly.
        let encoded = in_flight.encode("hello world", false).unwrap();
        assert!(!encoded.token_ids().is_empty());
    }

    #[tokio::test]
    async fn test_explicit_entry_is_never_superseded() {
        let registry = TokenizerRegistry::new();
        let explicit_id = TokenizerRegistry::generate_id();

        registry
            .load(&explicit_id, "model1", "explicit-source", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        for (source, provenance) in [
            ("second-explicit", TokenizerProvenance::Explicit),
            ("inferred-source", TokenizerProvenance::WorkerInferred),
        ] {
            let other_id = TokenizerRegistry::generate_id();
            let outcome = registry
                .load_with_provenance(&other_id, "model1", source, provenance, || async {
                    panic!("loader must not run when an explicit entry already exists");
                })
                .await
                .unwrap();
            assert!(!outcome.is_newly_loaded());
            assert_eq!(outcome.id(), explicit_id);
            assert_eq!(outcome.replaced_id(), None);
        }

        let entry = registry.get_by_name("model1").unwrap();
        assert_eq!(entry.id, explicit_id);
        assert_eq!(entry.source, "explicit-source");
        assert_eq!(registry.len(), 1);
    }

    #[tokio::test]
    async fn test_worker_inferred_does_not_supersede_worker_inferred() {
        let registry = TokenizerRegistry::new();
        let id1 = TokenizerRegistry::generate_id();
        let id2 = TokenizerRegistry::generate_id();

        registry
            .load_with_provenance(
                &id1,
                "model1",
                "inferred-1",
                TokenizerProvenance::WorkerInferred,
                || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
            )
            .await
            .unwrap();

        let outcome = registry
            .load_with_provenance(
                &id2,
                "model1",
                "inferred-2",
                TokenizerProvenance::WorkerInferred,
                || async { panic!("second inferred load must not call loader") },
            )
            .await
            .unwrap();
        assert!(!outcome.is_newly_loaded());
        assert_eq!(outcome.id(), id1);
        assert_eq!(registry.get_by_name("model1").unwrap().source, "inferred-1");
    }

    #[tokio::test]
    async fn test_failed_explicit_supersede_keeps_worker_inferred_entry() {
        let registry = TokenizerRegistry::new();
        let inferred_id = TokenizerRegistry::generate_id();

        registry
            .load_with_provenance(
                &inferred_id,
                "model1",
                "inferred-source",
                TokenizerProvenance::WorkerInferred,
                || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
            )
            .await
            .unwrap();

        let explicit_id = TokenizerRegistry::generate_id();
        let err = registry
            .load_with_provenance(
                &explicit_id,
                "model1",
                "bad-explicit",
                TokenizerProvenance::Explicit,
                || async { Err("path not found".to_string()) },
            )
            .await;
        assert!(matches!(err, Err(LoadError::LoadFailed(_))));

        let entry = registry.get_by_name("model1").unwrap();
        assert_eq!(entry.id, inferred_id);
        assert_eq!(entry.source, "inferred-source");
        assert_eq!(entry.provenance, TokenizerProvenance::WorkerInferred);
        assert_eq!(registry.len(), 1);
    }

    #[tokio::test]
    async fn test_concurrent_explicit_load_supersedes_in_flight_inferred_load() {
        let registry = Arc::new(TokenizerRegistry::new());
        let (inferred_started_tx, inferred_started_rx) = oneshot::channel();
        let (inferred_finish_tx, inferred_finish_rx) = oneshot::channel();
        let inferred_id = TokenizerRegistry::generate_id();

        let inferred_task = {
            let registry = Arc::clone(&registry);
            let inferred_id = inferred_id.clone();
            tokio::spawn(async move {
                registry
                    .load_with_provenance(
                        &inferred_id,
                        "model1",
                        "inferred-source",
                        TokenizerProvenance::WorkerInferred,
                        || async move {
                            inferred_started_tx.send(()).unwrap();
                            inferred_finish_rx.await.unwrap();
                            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                        },
                    )
                    .await
            })
        };
        inferred_started_rx.await.unwrap();

        let explicit_id = TokenizerRegistry::generate_id();
        let explicit_task = {
            let registry = Arc::clone(&registry);
            let explicit_id = explicit_id.clone();
            tokio::spawn(async move {
                registry
                    .load_with_provenance(
                        &explicit_id,
                        "model1",
                        "explicit-source",
                        TokenizerProvenance::Explicit,
                        || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
                    )
                    .await
            })
        };
        // Both loads share the same per-name lock (map + inferred + explicit = 3).
        wait_for_lock_clones(&registry, "model1", 3).await;

        inferred_finish_tx.send(()).unwrap();
        let inferred_outcome = inferred_task.await.unwrap().unwrap();
        assert!(matches!(inferred_outcome, LoadOutcome::Loaded { ref id } if id == &inferred_id));

        let explicit_outcome = explicit_task.await.unwrap().unwrap();
        assert_eq!(explicit_outcome.id(), explicit_id);
        assert_eq!(explicit_outcome.replaced_id(), Some(inferred_id.as_str()));

        let entry = registry.get_by_name("model1").unwrap();
        assert_eq!(entry.id, explicit_id);
        assert_eq!(entry.source, "explicit-source");
        assert_eq!(entry.provenance, TokenizerProvenance::Explicit);
        assert_eq!(registry.len(), 1);
        assert!(!registry.contains_id(&inferred_id));
        assert!(registry.loading_locks.is_empty());
    }

    #[tokio::test]
    async fn test_concurrent_inferred_load_waiting_on_explicit_load_does_not_replace_it() {
        let registry = Arc::new(TokenizerRegistry::new());
        let (explicit_started_tx, explicit_started_rx) = oneshot::channel();
        let (explicit_finish_tx, explicit_finish_rx) = oneshot::channel();
        let explicit_id = TokenizerRegistry::generate_id();

        let explicit_task = {
            let registry = Arc::clone(&registry);
            let explicit_id = explicit_id.clone();
            tokio::spawn(async move {
                registry
                    .load_with_provenance(
                        &explicit_id,
                        "model1",
                        "explicit-source",
                        TokenizerProvenance::Explicit,
                        || async move {
                            explicit_started_tx.send(()).unwrap();
                            explicit_finish_rx.await.unwrap();
                            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                        },
                    )
                    .await
            })
        };
        explicit_started_rx.await.unwrap();

        let inferred_id = TokenizerRegistry::generate_id();
        let inferred_task = {
            let registry = Arc::clone(&registry);
            let inferred_id = inferred_id.clone();
            tokio::spawn(async move {
                registry
                    .load_with_provenance(
                        &inferred_id,
                        "model1",
                        "inferred-source",
                        TokenizerProvenance::WorkerInferred,
                        || async {
                            panic!("waiting inferred load must not run after explicit publishes");
                        },
                    )
                    .await
            })
        };
        wait_for_lock_clones(&registry, "model1", 3).await;

        explicit_finish_tx.send(()).unwrap();
        assert!(explicit_task.await.unwrap().unwrap().is_newly_loaded());
        let inferred_outcome = inferred_task.await.unwrap().unwrap();
        assert!(!inferred_outcome.is_newly_loaded());
        assert_eq!(inferred_outcome.id(), explicit_id);

        assert_eq!(registry.len(), 1);
        assert_eq!(registry.get_by_name("model1").unwrap().id, explicit_id);
        assert!(registry.loading_locks.is_empty());
    }

    #[tokio::test]
    async fn test_concurrent_explicit_loads_against_inferred_entry_load_once() {
        let registry = Arc::new(TokenizerRegistry::new());
        let inferred_id = TokenizerRegistry::generate_id();
        registry
            .load_with_provenance(
                &inferred_id,
                "model1",
                "inferred-source",
                TokenizerProvenance::WorkerInferred,
                || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
            )
            .await
            .unwrap();

        let (first_started_tx, first_started_rx) = oneshot::channel();
        let (first_finish_tx, first_finish_rx) = oneshot::channel();
        let first_id = TokenizerRegistry::generate_id();
        let first = {
            let registry = Arc::clone(&registry);
            let first_id = first_id.clone();
            tokio::spawn(async move {
                registry
                    .load_with_provenance(
                        &first_id,
                        "model1",
                        "explicit-1",
                        TokenizerProvenance::Explicit,
                        || async move {
                            first_started_tx.send(()).unwrap();
                            first_finish_rx.await.unwrap();
                            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                        },
                    )
                    .await
            })
        };
        first_started_rx.await.unwrap();

        let second_id = TokenizerRegistry::generate_id();
        let second = {
            let registry = Arc::clone(&registry);
            let second_id = second_id.clone();
            tokio::spawn(async move {
                registry
                    .load_with_provenance(
                        &second_id,
                        "model1",
                        "explicit-2",
                        TokenizerProvenance::Explicit,
                        || async {
                            panic!("second explicit load must see the first explicit entry");
                        },
                    )
                    .await
            })
        };
        wait_for_lock_clones(&registry, "model1", 3).await;

        first_finish_tx.send(()).unwrap();
        let first_outcome = first.await.unwrap().unwrap();
        assert_eq!(first_outcome.id(), first_id);
        assert_eq!(first_outcome.replaced_id(), Some(inferred_id.as_str()));

        let second_outcome = second.await.unwrap().unwrap();
        assert!(!second_outcome.is_newly_loaded());
        assert_eq!(second_outcome.id(), first_id);

        assert_eq!(registry.len(), 1);
        assert_eq!(registry.get_by_name("model1").unwrap().id, first_id);
        assert!(!registry.contains_id(&inferred_id));
        assert!(registry.loading_locks.is_empty());
    }

    #[tokio::test]
    async fn test_restore_if_absent_preserves_provenance_and_never_supersedes() {
        let registry = TokenizerRegistry::new();
        let inferred_id = TokenizerRegistry::generate_id();
        registry
            .load_with_provenance(
                &inferred_id,
                "model1",
                "inferred-source",
                TokenizerProvenance::WorkerInferred,
                || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
            )
            .await
            .unwrap();

        let removed = registry.remove("model1").unwrap();
        assert_eq!(removed.provenance, TokenizerProvenance::WorkerInferred);

        let restored = registry.restore_if_absent(removed).await.unwrap();
        assert!(matches!(restored, LoadOutcome::Loaded { ref id } if id == &inferred_id));
        assert_eq!(
            registry.provenance_of("model1"),
            Some(TokenizerProvenance::WorkerInferred)
        );

        // Restoring an explicit entry must not supersede a fresh worker-inferred entry.
        let explicit_id = TokenizerRegistry::generate_id();
        registry
            .load(&explicit_id, "model2", "old-explicit", || async {
                Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();
        let removed_explicit = registry.remove("model2").unwrap();
        let fresh_inferred_id = TokenizerRegistry::generate_id();
        registry
            .load_with_provenance(
                &fresh_inferred_id,
                "model2",
                "fresh-inferred",
                TokenizerProvenance::WorkerInferred,
                || async { Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>) },
            )
            .await
            .unwrap();

        let outcome = registry.restore_if_absent(removed_explicit).await.unwrap();
        assert!(!outcome.is_newly_loaded());
        assert_eq!(outcome.id(), fresh_inferred_id);
        assert_eq!(
            registry.get_by_name("model2").unwrap().id,
            fresh_inferred_id
        );
    }
}
