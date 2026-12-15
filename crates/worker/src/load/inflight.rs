//! A worker's load bookkeeping on the request path: the routing-key load
//! (how many distinct sticky keys are in flight on the worker, and how many
//! requests each) and the RAII guard that holds a request's load, keyed or
//! not, until the request ends.

use std::{
    any::{Any, TypeId},
    fmt,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, OnceLock,
    },
};

use dashmap::mapref::entry::Entry;

use crate::{
    identity::{basic::Worker, endpoint::Endpoint},
    metrics::writers::{Metrics, WorkerHandles},
};

pub struct WorkerRoutingKeyLoad {
    /// The handles of the gauge it sets; they carry the worker URL.
    metrics: WorkerHandles,
    /// Built by the first keyed request: the map takes four shards a CPU up
    /// front, and a worker that serves no sticky session never reads it.
    active_routing_keys: OnceLock<dashmap::DashMap<String, usize>>,
    /// How many keys the map holds. The map's own length locks every shard
    /// (four a CPU), and every keyed request reads the count twice.
    active_keys: AtomicUsize,
}

impl WorkerRoutingKeyLoad {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            metrics: WorkerHandles::new(url),
            active_routing_keys: OnceLock::new(),
            active_keys: AtomicUsize::new(0),
        }
    }

    pub fn value(&self) -> usize {
        self.active_keys.load(Ordering::Relaxed)
    }

    /// In-flight requests for one routing key.
    pub fn key_inflight(&self, routing_key: &str) -> usize {
        self.active_routing_keys
            .get()
            .and_then(|keys| keys.get(routing_key))
            .map_or(0, |count| *count)
    }

    pub fn increment(&self, routing_key: &str) {
        // A key already in flight, the common case of a sticky session, is
        // bumped in place; the map's own copy of the key is built only for
        // the key's first request, after the lookup has let its shard go.
        let keys = self.active_routing_keys.get_or_init(dashmap::DashMap::new);
        match keys.get_mut(routing_key) {
            Some(mut count) => *count += 1,
            None => match keys.entry(routing_key.to_string()) {
                Entry::Occupied(mut count) => *count.get_mut() += 1,
                Entry::Vacant(slot) => {
                    // Counted under the key's shard lock, so the key's
                    // removal can never be counted first.
                    self.active_keys.fetch_add(1, Ordering::Relaxed);
                    slot.insert(1);
                }
            },
        }
        self.update_metrics();
    }

    pub fn decrement(&self, routing_key: &str) {
        // One pass over the key's shard, with nothing built for the lookup:
        // the count moves in place and the key leaves the map with its last
        // request. What the count was is kept for the warnings, which are
        // written once the shard is released.
        let mut before = None;
        let removed = self.active_routing_keys.get().and_then(|keys| {
            keys.remove_if_mut(routing_key, |_, count| {
                let was = *count;
                before = Some(was);
                *count = was.saturating_sub(1);
                was == 1
            })
        });
        if removed.is_some() {
            self.active_keys.fetch_sub(1, Ordering::Relaxed);
        }
        match before {
            Some(1..) => {}
            Some(0) => {
                tracing::warn!(
                    worker_url = %Endpoint::redacted_str(self.metrics.url()),
                    routing_key = %routing_key,
                    "Attempted to decrement routing key counter that is already at 0"
                );
            }
            None => {
                tracing::warn!(
                    worker_url = %Endpoint::redacted_str(self.metrics.url()),
                    routing_key = %routing_key,
                    "Attempted to decrement non-existent routing key"
                );
            }
        }
        self.update_metrics();
    }

    fn update_metrics(&self) {
        Metrics::set_worker_routing_keys_active(&self.metrics, self.value());
    }
}

impl fmt::Debug for WorkerRoutingKeyLoad {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerRoutingKeyLoad")
            .field("url", &self.metrics.url())
            .field("active_routing_keys", &self.value())
            .finish()
    }
}

/// Value kept by a [`WorkerLoadGuard`] until the guard is dropped.
///
/// [`Self::before_release`] runs immediately before the guard decrements the
/// worker's in-flight load, while `Drop` runs after the decrement.
pub trait GuardKept: Any + Send + Sync {
    /// Exposes the kept value for downcasting via [`WorkerLoadGuard::kept`].
    fn as_any(&self) -> &(dyn Any + Send + Sync);

    /// Looks up a payload of concrete type `type_id` across this value or any
    /// chained payloads ([`WorkerLoadGuard::kept_ref`]).
    fn find_any(&self, type_id: TypeId) -> Option<&(dyn Any + Send + Sync)> {
        let any = self.as_any();
        (any.type_id() == type_id).then_some(any)
    }

    /// Visits every payload of concrete type `type_id` across this value and
    /// any chained payloads from newest to oldest, stopping and returning
    /// `true` on the first match accepted by `visit`.
    #[doc(hidden)]
    fn visit_any(
        &self,
        type_id: TypeId,
        visit: &mut dyn FnMut(&(dyn Any + Send + Sync)) -> bool,
    ) -> bool {
        let any = self.as_any();
        any.type_id() == type_id && visit(any)
    }

    /// Called immediately before [`WorkerLoadGuard`] decrements the worker's
    /// in-flight load on drop.
    fn before_release(&mut self) {}

    /// Runs release bookkeeping around [`WorkerLoadGuard`]'s worker load
    /// decrement (`decrement`), which must be invoked once. Defaults to
    /// calling [`Self::before_release`] followed by `decrement()`.
    #[doc(hidden)]
    fn release_with(&mut self, decrement: &mut dyn FnMut()) {
        self.before_release();
        decrement();
    }

    /// Whether this leaf is a [`PlainKept`] wrapper from [`WorkerLoadGuard::keeping`].
    #[doc(hidden)]
    fn is_plain(&self) -> bool {
        false
    }

    /// Returns the plain payload attached via [`WorkerLoadGuard::keeping`] if
    /// present in this value or chain.
    #[doc(hidden)]
    fn plain_any(&self) -> Option<&(dyn Any + Send + Sync)> {
        None
    }

    /// Fast-path replacement when this node (or the head of a chain) is
    /// already a [`PlainKept`], replacing it in place with zero allocation.
    #[doc(hidden)]
    fn replace_head_plain(&mut self, _next: &mut Option<Box<dyn Any + Send + Sync>>) -> bool {
        false
    }

    /// Removes any nested [`PlainKept`] leaf from a [`ChainedKept`] subtree
    /// without changing the relative order of release hooks. Returns
    /// `Some(surviving)` when this node itself collapses to one child.
    #[doc(hidden)]
    fn unlink_plain(&mut self) -> Option<Box<dyn GuardKept>> {
        None
    }
}

/// Zero-sized placeholder used only transiently while collapsing a
/// [`ChainedKept`] node (never heap-allocated, never left in a live chain).
struct EmptyKept;

impl GuardKept for EmptyKept {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }
}

/// Adapter that wraps an arbitrary `Box<dyn Any + Send + Sync>` behind
/// [`GuardKept`] so [`WorkerLoadGuard`] keeps a single 16-byte trait-object
/// slot (56 bytes total on 64-bit) while preserving [`WorkerLoadGuard::keeping`].
struct PlainKept(Box<dyn Any + Send + Sync>);

impl GuardKept for PlainKept {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self.0.as_ref()
    }

    fn is_plain(&self) -> bool {
        true
    }

    fn plain_any(&self) -> Option<&(dyn Any + Send + Sync)> {
        Some(self.0.as_ref())
    }

    fn replace_head_plain(&mut self, next: &mut Option<Box<dyn Any + Send + Sync>>) -> bool {
        let Some(replacement) = next.take() else {
            return false;
        };
        self.0 = replacement;
        true
    }
}

/// Composes payloads attached via [`WorkerLoadGuard::keeping`] and
/// [`WorkerLoadGuard::keeping_with_release`] without dropping existing release
/// hooks or hiding earlier payloads from [`WorkerLoadGuard::kept_ref`].
struct ChainedKept {
    head: Box<dyn GuardKept>,
    tail: Box<dyn GuardKept>,
}

impl GuardKept for ChainedKept {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self.head.as_any()
    }

    fn find_any(&self, type_id: TypeId) -> Option<&(dyn Any + Send + Sync)> {
        self.head
            .find_any(type_id)
            .or_else(|| self.tail.find_any(type_id))
    }

    fn visit_any(
        &self,
        type_id: TypeId,
        visit: &mut dyn FnMut(&(dyn Any + Send + Sync)) -> bool,
    ) -> bool {
        self.head.visit_any(type_id, visit) || self.tail.visit_any(type_id, visit)
    }

    fn before_release(&mut self) {
        self.head.before_release();
        self.tail.before_release();
    }

    fn release_with(&mut self, decrement: &mut dyn FnMut()) {
        self.head
            .release_with(&mut || self.tail.release_with(decrement));
    }

    fn plain_any(&self) -> Option<&(dyn Any + Send + Sync)> {
        self.head.plain_any().or_else(|| self.tail.plain_any())
    }

    fn replace_head_plain(&mut self, next: &mut Option<Box<dyn Any + Send + Sync>>) -> bool {
        self.head.replace_head_plain(next)
    }

    fn unlink_plain(&mut self) -> Option<Box<dyn GuardKept>> {
        if self.head.is_plain() {
            return Some(std::mem::replace(&mut self.tail, Box::new(EmptyKept)));
        }
        if self.tail.is_plain() {
            return Some(std::mem::replace(&mut self.head, Box::new(EmptyKept)));
        }
        if let Some(collapsed) = self.head.unlink_plain() {
            self.head = collapsed;
        } else if let Some(collapsed) = self.tail.unlink_plain() {
            self.tail = collapsed;
        }
        None
    }
}

/// RAII guard for worker load management
///
/// Automatically decrements worker load when dropped. A streaming handler
/// returns at once and keeps producing from a task, so it hands the guard
/// to the response body's own stream (the routers' guarded stream), which drops it
/// when the body is dropped: at the stream's end or the client's disconnect.
///
/// A guard can keep one value of its maker's to the request's end
/// ([`WorkerLoadGuard::keeping`], [`WorkerLoadGuard::keeping_with_release`]).
/// The guard never reads it: it hands it back to its maker's question
/// ([`WorkerLoadGuard::kept`]) and lets it go where the guard is dropped,
/// behind the worker's load.
pub struct WorkerLoadGuard {
    worker: Arc<dyn Worker>,
    routing_key: Option<String>,
    /// What the guard's maker left with it ([`Self::keeping`]). The last
    /// field: it is dropped behind the load's release and the worker's
    /// handle.
    kept: Option<Box<dyn GuardKept>>,
}

impl WorkerLoadGuard {
    /// Guard keyed by the caller-resolved effective sticky key (rid-derived
    /// wins over the header), so keyed-load accounting matches selection.
    pub fn with_key(worker: Arc<dyn Worker>, routing_key: Option<&str>) -> Self {
        Self::with_owned_key(worker, routing_key.map(String::from))
    }

    /// The guard's one copy of the key, made by the constructor that resolved
    /// it; the worker's keyed-load bookkeeping borrows it from here on.
    // Always in line: on every request's path, and the call cost more than the body.
    #[inline(always)]
    fn with_owned_key(worker: Arc<dyn Worker>, routing_key: Option<String>) -> Self {
        worker.increment_load();
        Self::from_acquired_load(worker, routing_key)
    }

    pub fn try_new_with_key(
        worker: Arc<dyn Worker>,
        routing_key: Option<&str>,
        max: usize,
    ) -> Option<Self> {
        if !worker.try_increment_load(max) {
            return None;
        }
        Some(Self::from_acquired_load(
            worker,
            routing_key.map(String::from),
        ))
    }

    /// Acquire another load guard for the same worker and routing key.
    ///
    /// This is explicit instead of implementing `Clone` because replication
    /// increments externally visible worker load.
    pub fn replicate(&self) -> Self {
        self.worker.increment_load();
        if let Some(ref key) = self.routing_key {
            self.worker.increment_routing_key_load(key);
        }

        Self {
            worker: Arc::clone(&self.worker),
            routing_key: self.routing_key.clone(),
            kept: None,
        }
    }

    /// A load guard on `worker` under this guard's routing key: for a
    /// request that moves to another worker behind its guard. It raises
    /// `worker`'s load. This guard stands until it is dropped.
    pub fn onto(&self, worker: Arc<dyn Worker>) -> Self {
        Self::with_owned_key(worker, self.routing_key.clone())
    }

    /// This guard, counted under `routing_key` from here on: for a request
    /// whose key is known only behind the guard's making. The worker and
    /// its load stand, and what the guard keeps stays with it. The key's
    /// count is raised before the count of the key the guard held is
    /// lowered, so the request is at no instant counted under no key. A
    /// guard that holds `routing_key` already is handed back as it is.
    #[must_use]
    pub fn under_key(mut self, routing_key: &str) -> Self {
        if self.routing_key.as_deref() == Some(routing_key) {
            return self;
        }
        self.worker.increment_routing_key_load(routing_key);
        if let Some(held) = self.routing_key.replace(routing_key.to_owned()) {
            self.worker.decrement_routing_key_load(&held);
        }
        self
    }

    fn from_acquired_load(worker: Arc<dyn Worker>, routing_key: Option<String>) -> Self {
        if let Some(ref key) = routing_key {
            worker.increment_routing_key_load(key);
        }

        Self {
            worker,
            routing_key,
            kept: None,
        }
    }

    /// This guard, keeping `kept` until the guard is dropped: a value whose
    /// own drop tells the guard's maker that the request ended. The guard
    /// never reads it. It is let go behind the worker's load, which the
    /// guard's drop lowers first. Replacing a previous plain payload drops
    /// that previous payload immediately while preserving any release hook
    /// attached via [`Self::keeping_with_release`]. A guard made of this one
    /// ([`Self::replicate`], [`Self::onto`]) keeps nothing.
    #[must_use]
    pub fn keeping(mut self, kept: Box<dyn Any + Send + Sync>) -> Self {
        if let Some(existing) = self.kept.as_mut() {
            let mut next = Some(kept);
            if existing.replace_head_plain(&mut next) {
                return self;
            }
            let Some(kept) = next else {
                return self;
            };
            if let Some(collapsed) = existing.unlink_plain() {
                *existing = collapsed;
            }
            return self.keeping_with_release(Box::new(PlainKept(kept)));
        }
        self.kept = Some(Box::new(PlainKept(kept)));
        self
    }

    /// Like [`Self::keeping`], storing `kept` directly behind a single
    /// [`GuardKept`] trait-object slot (zero extra wrapper allocation) and
    /// invoking [`GuardKept::before_release`] immediately before the guard
    /// lowers the worker's in-flight load. If the guard already keeps a value,
    /// both are preserved and searchable via [`Self::kept_ref`].
    #[must_use]
    pub fn keeping_with_release(mut self, kept: Box<dyn GuardKept>) -> Self {
        self.kept = Some(match self.kept.take() {
            Some(tail) => Box::new(ChainedKept { head: kept, tail }),
            None => kept,
        });
        self
    }

    /// What the guard keeps for its maker ([`Self::keeping`],
    /// [`Self::keeping_with_release`]), for that maker to find again while the
    /// guard stands: returns the plain payload from [`Self::keeping`] if
    /// present (so attaching internal release hooks does not shadow a host's
    /// payload), or otherwise the most recently attached
    /// [`Self::keeping_with_release`] payload. Use [`Self::kept_ref`] to look
    /// up any specific payload type across chained hooks. `None` for a guard
    /// that keeps nothing.
    #[inline]
    #[must_use]
    pub fn kept(&self) -> Option<&(dyn Any + Send + Sync)> {
        let kept = self.kept.as_deref()?;
        Some(kept.plain_any().unwrap_or_else(|| kept.as_any()))
    }

    /// Finds the most recently attached kept payload of type `T` across any
    /// chained payloads on this guard.
    #[inline]
    #[must_use]
    pub fn kept_ref<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.kept
            .as_deref()?
            .find_any(TypeId::of::<T>())?
            .downcast_ref::<T>()
    }

    /// Returns whether any kept payload of type `T` across the chain on this
    /// guard satisfies `pred`.
    #[inline]
    #[must_use]
    pub fn has_kept<T: Any + Send + Sync>(&self, mut pred: impl FnMut(&T) -> bool) -> bool {
        let Some(kept) = self.kept.as_deref() else {
            return false;
        };
        kept.visit_any(TypeId::of::<T>(), &mut |any| {
            any.downcast_ref::<T>().is_some_and(&mut pred)
        })
    }

    /// Whether this guard counts `worker`'s load: the same worker object.
    #[must_use]
    pub fn counts(&self, worker: &Arc<dyn Worker>) -> bool {
        Arc::ptr_eq(&self.worker, worker)
    }

    /// The routing key this guard's count stands under on its worker, as
    /// the guard holds it now ([`Self::under_key`] moves it). `None` for a
    /// guard that counts under no key. A caller that reads that key's count
    /// on the worker asks it, to tell whether the count holds the guard's
    /// own request.
    #[must_use]
    pub fn routing_key(&self) -> Option<&str> {
        self.routing_key.as_deref()
    }
}

impl Drop for WorkerLoadGuard {
    // Always in line: on every request's path, and the call cost more than the body.
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(kept) = self.kept.as_mut() {
            let worker = &self.worker;
            let mut decremented = false;
            kept.release_with(&mut || {
                if !decremented {
                    decremented = true;
                    worker.decrement_load();
                }
            });
            if !decremented {
                worker.decrement_load();
            }
        } else {
            self.worker.decrement_load();
        }
        if let Some(ref key) = self.routing_key {
            self.worker.decrement_routing_key_load(key);
        }
        // Every request path releases its worker load here, so this is where
        // policies learn that the request ended, whatever the outcome.
        if let Some(sink) = self.worker.completion_sink() {
            sink.request_completed(self.worker.as_ref());
        }
    }
}

#[cfg(test)]
mod tests {
    use dashmap::DashMap;

    use super::*;
    use crate::{
        identity::basic::RequestCompletionSink, test_support::BasicWorkerBuilder,
        worker::WorkerType,
    };

    #[test]
    fn test_worker_routing_key_load_increment_decrement() {
        let load = WorkerRoutingKeyLoad::new("http://test:8000");
        assert_eq!(load.value(), 0);

        load.increment("key1");
        assert_eq!(load.value(), 1);

        load.increment("key2");
        assert_eq!(load.value(), 2);

        load.increment("key1");
        assert_eq!(load.value(), 2);

        load.decrement("key1");
        assert_eq!(load.value(), 2);

        load.decrement("key1");
        assert_eq!(load.value(), 1);

        load.decrement("key2");
        assert_eq!(load.value(), 0);
    }

    #[test]
    fn test_worker_routing_key_load_builds_its_map_on_the_first_key() {
        let load = WorkerRoutingKeyLoad::new("http://test:8000");
        assert_eq!(load.key_inflight("key1"), 0);
        load.decrement("key1");
        assert_eq!(load.value(), 0);
        assert!(load.active_routing_keys.get().is_none());

        load.increment("key1");
        assert_eq!(load.key_inflight("key1"), 1);
        assert!(load.active_routing_keys.get().is_some());
    }

    #[test]
    fn test_worker_routing_key_load_cleanup_on_zero() {
        let load = WorkerRoutingKeyLoad::new("http://test:8000");

        load.increment("key1");
        load.increment("key2");
        load.increment("key3");
        assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 3);

        load.decrement("key1");
        assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 2);

        load.decrement("key2");
        assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 1);

        load.decrement("key3");
        assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 0);
    }

    #[test]
    fn test_worker_routing_key_load_multiple_requests_same_key() {
        let load = WorkerRoutingKeyLoad::new("http://test:8000");

        load.increment("key-1");
        load.increment("key-1");
        load.increment("key-1");
        assert_eq!(load.value(), 1);

        load.decrement("key-1");
        assert_eq!(load.value(), 1);

        load.decrement("key-1");
        assert_eq!(load.value(), 1);

        load.decrement("key-1");
        assert_eq!(load.value(), 0);
        assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 0);
    }

    #[test]
    fn test_worker_routing_key_load_value_takes_no_shard_lock() {
        use std::{sync::mpsc, thread, time::Duration};

        let load = WorkerRoutingKeyLoad::new("http://test:8000");
        load.increment("key1");

        // A held entry keeps its shard locked, as a request on another
        // thread does while it counts itself in.
        let held = load
            .active_routing_keys
            .get()
            .and_then(|keys| keys.get_mut("key1"));
        let (tx, rx) = mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(|| tx.send(load.value()));
            let read = rx.recv_timeout(Duration::from_secs(10));
            drop(held);
            assert_eq!(read, Ok(1));
        });
    }

    #[test]
    fn test_worker_routing_key_load_count_matches_map_after_churn() {
        use std::thread;

        let load = WorkerRoutingKeyLoad::new("http://test:8000");
        load.increment("held");

        // Eight threads count four shared keys in and out, so a key's
        // first request races another's and a removal races a re-insert.
        thread::scope(|scope| {
            for thread_index in 0..8 {
                let load = &load;
                scope.spawn(move || {
                    for round in 0..2_000 {
                        let key = format!("key{}", (round + thread_index) % 4);
                        load.increment(&key);
                        load.decrement(&key);
                    }
                });
            }
        });

        assert_eq!(load.value(), 1);
        assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 1);
    }

    #[test]
    fn test_worker_routing_key_load_decrement_nonexistent() {
        let load = WorkerRoutingKeyLoad::new("http://test:8000");
        load.decrement("nonexistent");
        assert_eq!(load.value(), 0);
    }

    #[test]
    fn test_worker_load_guard_with_routing_key() {
        use crate::test_support::BasicWorkerBuilder;

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://test:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );

        assert_eq!(worker.load(), 0);
        assert_eq!(worker.routing_key_load(), 0);

        {
            let _guard = WorkerLoadGuard::with_key(worker.clone(), Some("key-123"));
            assert_eq!(worker.load(), 1);
            assert_eq!(worker.routing_key_load(), 1);
        }

        assert_eq!(worker.load(), 0);
        assert_eq!(worker.routing_key_load(), 0);
    }

    #[test]
    fn test_worker_load_guard_without_routing_key() {
        use crate::test_support::BasicWorkerBuilder;

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://test:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );

        assert_eq!(worker.load(), 0);
        assert_eq!(worker.routing_key_load(), 0);

        {
            let _guard = WorkerLoadGuard::with_key(worker.clone(), None);
            assert_eq!(worker.load(), 1);
            assert_eq!(worker.routing_key_load(), 0);
        }

        assert_eq!(worker.load(), 0);
        assert_eq!(worker.routing_key_load(), 0);
    }

    #[test]
    fn test_worker_load_guard_multiple_same_routing_key() {
        use crate::test_support::BasicWorkerBuilder;

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://test:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );

        let guard1 = WorkerLoadGuard::with_key(worker.clone(), Some("key-123"));
        assert_eq!(worker.load(), 1);
        assert_eq!(worker.routing_key_load(), 1);

        let guard2 = WorkerLoadGuard::with_key(worker.clone(), Some("key-123"));
        assert_eq!(worker.load(), 2);
        assert_eq!(worker.routing_key_load(), 1);

        drop(guard1);
        assert_eq!(worker.load(), 1);
        assert_eq!(worker.routing_key_load(), 1);

        drop(guard2);
        assert_eq!(worker.load(), 0);
        assert_eq!(worker.routing_key_load(), 0);
    }

    #[test]
    fn test_worker_load_guard_respects_atomic_limit() {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://test:8000")
                .worker_type(WorkerType::Prefill)
                .build(),
        );

        let first = WorkerLoadGuard::try_new_with_key(Arc::clone(&worker), None, 1).unwrap();
        assert!(WorkerLoadGuard::try_new_with_key(Arc::clone(&worker), None, 1).is_none());

        drop(first);
        let second = WorkerLoadGuard::try_new_with_key(Arc::clone(&worker), None, 1).unwrap();
        drop(second);
        assert_eq!(worker.load(), 0);
    }

    /// Records which worker URLs reported a completion.
    #[derive(Debug, Default)]
    struct CompletionSpy(std::sync::Mutex<Vec<String>>);

    impl RequestCompletionSink for CompletionSpy {
        fn request_completed(&self, worker: &dyn Worker) {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(worker.url().to_string());
        }
    }

    #[test]
    fn load_guard_drop_reports_the_completion_to_the_installed_sink() {
        let spy = Arc::new(CompletionSpy::default());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );
        worker.set_completion_sink(Some(Arc::clone(&spy) as Arc<dyn RequestCompletionSink>));

        let guard = WorkerLoadGuard::with_key(Arc::clone(&worker), Some("session-a"));
        let twin = guard.replicate();
        assert_eq!(worker.load(), 2);
        assert!(
            spy.0.lock().unwrap().is_empty(),
            "nothing completes while guards live"
        );
        drop(guard);
        assert_eq!(worker.load(), 1);
        assert_eq!(spy.0.lock().unwrap().as_slice(), ["http://w1:8000"]);
        drop(twin);
        assert_eq!(worker.load(), 0);
        assert_eq!(
            spy.0.lock().unwrap().len(),
            2,
            "each held load reports once"
        );

        // Without a sink the guard is exactly what it was.
        worker.set_completion_sink(None);
        drop(WorkerLoadGuard::with_key(Arc::clone(&worker), None));
        assert_eq!(spy.0.lock().unwrap().len(), 2);
    }

    /// Writes down, where it is dropped, its worker's load plus one hundred.
    struct LoadAtDrop(Arc<dyn Worker>, Arc<AtomicUsize>);

    impl Drop for LoadAtDrop {
        fn drop(&mut self) {
            self.1.store(self.0.load() + 100, Ordering::Relaxed);
        }
    }

    /// Records the worker's load before release and again on drop.
    struct LoadAcrossRelease(Arc<dyn Worker>, Arc<AtomicUsize>, Arc<AtomicUsize>);

    impl GuardKept for LoadAcrossRelease {
        fn as_any(&self) -> &(dyn Any + Send + Sync) {
            self
        }

        fn before_release(&mut self) {
            self.1.store(self.0.load() + 100, Ordering::Relaxed);
        }
    }

    impl Drop for LoadAcrossRelease {
        fn drop(&mut self) {
            self.2.store(self.0.load() + 100, Ordering::Relaxed);
        }
    }

    #[test]
    fn a_guard_notifies_before_release_ahead_of_its_load_decrement() {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );
        let before = Arc::new(AtomicUsize::new(0));
        let after = Arc::new(AtomicUsize::new(0));
        let kept = LoadAcrossRelease(Arc::clone(&worker), Arc::clone(&before), Arc::clone(&after));
        let guard = WorkerLoadGuard::with_key(Arc::clone(&worker), None)
            .keeping_with_release(Box::new(kept));
        assert_eq!(worker.load(), 1);
        drop(guard);
        assert_eq!(
            before.load(Ordering::Relaxed),
            101,
            "ahead of the decrement"
        );
        assert_eq!(after.load(Ordering::Relaxed), 100, "behind the decrement");
    }

    #[test]
    fn keeping_still_accepts_arbitrary_any_payloads_and_keeps_guard_size_unchanged() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<WorkerLoadGuard>(), 56);

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );
        let before = Arc::new(AtomicUsize::new(0));
        let after = Arc::new(AtomicUsize::new(0));
        let hook = LoadAcrossRelease(Arc::clone(&worker), Arc::clone(&before), Arc::clone(&after));
        let guard = WorkerLoadGuard::with_key(Arc::clone(&worker), None)
            .keeping(Box::new(String::from("tag")))
            .keeping_with_release(Box::new(hook));
        assert_eq!(
            guard
                .kept()
                .and_then(|v| v.downcast_ref::<String>())
                .map(String::as_str),
            Some("tag"),
            "attaching a release hook must not shadow a host plain payload in kept()"
        );
        assert_eq!(guard.kept_ref::<String>().map(String::as_str), Some("tag"));
        drop(guard);
        assert_eq!(before.load(Ordering::Relaxed), 101);
        assert_eq!(after.load(Ordering::Relaxed), 100);

        // Reverse order: calling `keeping` after `keeping_with_release` must
        // preserve the release hook and expose both payloads.
        before.store(0, Ordering::Relaxed);
        after.store(0, Ordering::Relaxed);
        let hook2 = LoadAcrossRelease(Arc::clone(&worker), Arc::clone(&before), Arc::clone(&after));
        let guard2 = WorkerLoadGuard::with_key(Arc::clone(&worker), None)
            .keeping_with_release(Box::new(hook2))
            .keeping(Box::new(String::from("after")));
        assert_eq!(
            guard2
                .kept()
                .and_then(|v| v.downcast_ref::<String>())
                .map(String::as_str),
            Some("after")
        );
        assert_eq!(
            guard2.kept_ref::<String>().map(String::as_str),
            Some("after")
        );
        drop(guard2);
        assert_eq!(before.load(Ordering::Relaxed), 101);
        assert_eq!(after.load(Ordering::Relaxed), 100);

        // Replacing a plain payload behind multiple release hooks of the same
        // type drops the old plain payload immediately while preserving the
        // newest-match hook order (hook B stays ahead of hook A).
        use std::sync::atomic::AtomicBool;

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        struct TagHook(u32, Arc<AtomicUsize>);
        impl GuardKept for TagHook {
            fn as_any(&self) -> &(dyn Any + Send + Sync) {
                self
            }

            fn before_release(&mut self) {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let releases = Arc::new(AtomicUsize::new(0));
        let guard3 = WorkerLoadGuard::with_key(Arc::clone(&worker), None)
            .keeping(Box::new(DropFlag(Arc::clone(&dropped))))
            .keeping_with_release(Box::new(TagHook(1, Arc::clone(&releases))))
            .keeping_with_release(Box::new(TagHook(2, Arc::clone(&releases))));
        assert!(!dropped.load(Ordering::Relaxed));
        assert_eq!(guard3.kept_ref::<TagHook>().map(|h| h.0), Some(2));
        let guard3 = guard3.keeping(Box::new(String::from("replaced")));
        assert!(
            dropped.load(Ordering::Relaxed),
            "replacing a plain payload must drop the old plain payload immediately"
        );
        assert_eq!(
            guard3
                .kept()
                .and_then(|v| v.downcast_ref::<String>())
                .map(String::as_str),
            Some("replaced")
        );
        assert_eq!(
            guard3.kept_ref::<TagHook>().map(|h| h.0),
            Some(2),
            "replacing a plain payload must preserve newest-match release hook order"
        );
        assert!(
            guard3.has_kept::<TagHook>(|h| h.0 == 1),
            "has_kept must search older chained hooks of the same type"
        );
        assert!(guard3.has_kept::<TagHook>(|h| h.0 == 2));
        assert!(!guard3.has_kept::<TagHook>(|h| h.0 == 3));
        drop(guard3);
        assert_eq!(releases.load(Ordering::Relaxed), 2);
    }

    /// A guard keeps what its maker left with it until the guard is dropped,
    /// and lets it go behind the worker's load: the value reads a load the
    /// guard no longer holds. A guard made of that one keeps nothing.
    #[test]
    fn a_guard_lets_what_it_keeps_go_behind_its_load() {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );
        let seen = Arc::new(AtomicUsize::new(0));
        let kept = LoadAtDrop(Arc::clone(&worker), Arc::clone(&seen));
        let guard = WorkerLoadGuard::with_key(Arc::clone(&worker), None).keeping(Box::new(kept));
        let twin = guard.replicate();
        assert_eq!((worker.load(), seen.load(Ordering::Relaxed)), (2, 0));
        drop(guard);
        assert_eq!(seen.load(Ordering::Relaxed), 101, "behind the load");
        seen.store(0, Ordering::Relaxed);
        drop(twin);
        assert_eq!((worker.load(), seen.load(Ordering::Relaxed)), (0, 0));
    }

    /// A guard counts under another key from the call on: the worker's load
    /// stands, the key the guard held is counted no more, the new key is
    /// counted to the guard's drop, and what the guard keeps stays with it.
    /// A guard under that key already is handed back as it is, and a guard
    /// with no key takes one the same way.
    #[test]
    fn a_guard_counts_under_another_key_from_the_call_on() {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Prefill)
                .build(),
        );
        let counts = |key: &str| (worker.load(), worker.routing_key_inflight(key));
        let seen = Arc::new(AtomicUsize::new(0));
        let kept = LoadAtDrop(Arc::clone(&worker), Arc::clone(&seen));
        let guard =
            WorkerLoadGuard::with_key(Arc::clone(&worker), Some("route")).keeping(Box::new(kept));
        assert_eq!((counts("route"), counts("engine")), ((1, 1), (1, 0)));

        let guard = guard.under_key("engine");
        assert_eq!((counts("route"), counts("engine")), ((1, 0), (1, 1)));
        assert_eq!(worker.routing_key_load(), 1, "one key in flight, not two");
        let guard = guard.under_key("engine");
        assert_eq!(counts("engine"), (1, 1), "the same key counts once");
        assert_eq!(seen.load(Ordering::Relaxed), 0, "what it keeps stays");
        drop(guard);
        assert_eq!((counts("route"), counts("engine")), ((0, 0), (0, 0)));
        assert_eq!(seen.load(Ordering::Relaxed), 100, "behind the load");

        let plain = WorkerLoadGuard::with_key(Arc::clone(&worker), None).under_key("engine");
        assert_eq!(counts("engine"), (1, 1));
        drop(plain);
        assert_eq!((counts("engine"), worker.routing_key_load()), ((0, 0), 0));
    }
}
