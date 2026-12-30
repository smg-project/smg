use std::{
    collections::{BTreeSet, HashMap},
    num::NonZeroUsize,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use lru::LruCache;
use tokio::time::Instant;

// TokenSpeed accepts at most 4096 session IDs in one demote_sessions call.
const MAX_ASSOCIATIONS: NonZeroUsize = NonZeroUsize::new(4096).unwrap();

#[derive(Debug, Default)]
pub(crate) struct SessionCache {
    state: Arc<Mutex<State>>,
}

#[derive(Debug)]
struct IdleTimeout {
    after: Duration,
    // A single timeout makes completion order expiry order. Only a new success can refresh it.
    by_child: LruCache<Arc<str>, (Arc<str>, Instant)>,
}

impl IdleTimeout {
    fn cancel_pair(&mut self, parent: &Arc<str>, child: &Arc<str>) {
        if self
            .by_child
            .peek(child)
            .is_some_and(|(owner, _)| owner == parent)
        {
            self.by_child.pop(child);
        }
    }

    fn pop_due(&mut self, now: Instant) -> Option<(Arc<str>, Arc<str>)> {
        let (_, (_, since)) = self.by_child.peek_lru()?;
        if now.duration_since(*since) < self.after {
            return None;
        }
        let (child, (parent, _)) = self.by_child.pop_lru()?;
        Some((parent, child))
    }
}

#[derive(Debug)]
struct State {
    timeout: Option<IdleTimeout>,
    active: HashMap<Arc<str>, usize>,
    children: HashMap<Arc<str>, BTreeSet<Arc<str>>>,
    recent: LruCache<(Arc<str>, Arc<str>), ()>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            timeout: None,
            active: HashMap::new(),
            children: HashMap::new(),
            recent: LruCache::sparse(MAX_ASSOCIATIONS),
        }
    }
}

impl State {
    fn begin_request(&mut self, id: &Arc<str>) {
        *self.active.entry(Arc::clone(id)).or_default() += 1;
        if let Some(timeout) = &mut self.timeout {
            // A revisit cancels expiry even if this request later fails.
            timeout.by_child.pop(id);
        }
    }

    fn finish_request(&mut self, id: &Arc<str>, completed_parent: Option<&Arc<str>>) {
        let Some(count) = self.active.get_mut(id) else {
            return;
        };
        *count -= 1;
        let became_idle = *count == 0;
        if became_idle {
            self.active.remove(id);
        }

        let Some(parent) = completed_parent else {
            return;
        };
        self.remember(parent, id);
        if became_idle {
            if let Some(timeout) = &mut self.timeout {
                timeout
                    .by_child
                    .put(Arc::clone(id), (Arc::clone(parent), Instant::now()));
            }
        }
    }

    fn remember(&mut self, parent: &Arc<str>, child: &Arc<str>) {
        let pair = (Arc::clone(parent), Arc::clone(child));
        if self.recent.get(&pair).is_some() {
            return;
        }
        if let Some(((old_parent, old_child), ())) = self.recent.push(pair, ()) {
            Self::unlink(&mut self.children, &old_parent, &old_child);
            if let Some(timeout) = &mut self.timeout {
                timeout.cancel_pair(&old_parent, &old_child);
            }
        }
        self.children
            .entry(Arc::clone(parent))
            .or_default()
            .insert(Arc::clone(child));
    }

    fn unlink(
        by_parent: &mut HashMap<Arc<str>, BTreeSet<Arc<str>>>,
        parent: &Arc<str>,
        child: &Arc<str>,
    ) {
        if let Some(children) = by_parent.get_mut(parent) {
            children.remove(child);
            if children.is_empty() {
                by_parent.remove(parent);
            }
        }
    }

    fn take_idle_children(&mut self, parent: &Arc<str>) -> Vec<String> {
        let mut idle = Vec::new();
        if let Some(children) = self.children.get_mut(parent) {
            children.retain(|child| {
                if self.active.contains_key(child) {
                    return true;
                }
                self.recent.pop(&(Arc::clone(parent), Arc::clone(child)));
                if let Some(timeout) = &mut self.timeout {
                    timeout.by_child.pop(child);
                }
                idle.push(child.to_string());
                false
            });
            if children.is_empty() {
                self.children.remove(parent);
            }
        }
        idle
    }

    fn take_expired_children(&mut self, idle: &mut Vec<String>) {
        let Some(timeout) = &mut self.timeout else {
            return;
        };
        let now = Instant::now();
        while let Some(pair) = timeout.pop_due(now) {
            self.recent.pop(&pair);
            let (parent, child) = pair;
            Self::unlink(&mut self.children, &parent, &child);
            idle.push(child.to_string());
        }
    }
}

#[derive(Debug)]
pub(crate) struct SessionUse {
    state: Arc<Mutex<State>>,
    id: Arc<str>,
    parent: Option<Arc<str>>,
    completed: bool,
}

impl SessionCache {
    pub(crate) fn with_idle_timeout(after: Duration) -> Self {
        let timeout = IdleTimeout {
            after,
            by_child: LruCache::sparse(MAX_ASSOCIATIONS),
        };
        Self {
            state: Arc::new(Mutex::new(State {
                timeout: Some(timeout),
                ..State::default()
            })),
        }
    }

    /// The callback enqueues synchronously under the admission lock so a new child request cannot
    /// overtake a hint for that child.
    pub(crate) fn begin(
        &self,
        id: &str,
        parent: Option<&str>,
        demote: impl FnOnce(Vec<String>),
    ) -> SessionUse {
        let usage = SessionUse {
            state: Arc::clone(&self.state),
            id: Arc::from(id),
            parent: parent.map(Arc::from),
            completed: false,
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.begin_request(&usage.id);
        let mut idle = state.take_idle_children(&usage.id);
        state.take_expired_children(&mut idle);
        if !idle.is_empty() {
            demote(idle);
        }
        usage
    }
}

impl SessionUse {
    /// Record the engine's terminal output. Dropping an unfinished request
    /// clears its activity without adding a child to its parent's history.
    pub(crate) fn complete(mut self) {
        self.completed = true;
    }
}

impl Drop for SessionUse {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let completed_parent = self.parent.as_ref().filter(|_| self.completed);
        state.finish_request(&self.id, completed_parent);
    }
}

#[cfg(test)]
mod tests {
    use tokio::time::advance;

    use super::*;

    fn no_hints(ids: Vec<String>) {
        panic!("unexpected demotion {ids:?}");
    }

    fn arrive(cache: &SessionCache, id: &str, parent: Option<&str>) -> (SessionUse, Vec<String>) {
        let mut hints = Vec::new();
        let usage = cache.begin(id, parent, |ids| {
            assert!(!ids.is_empty());
            hints = ids;
        });
        (usage, hints)
    }

    #[tokio::test(start_paused = true)]
    async fn a_parent_demotes_only_its_idle_direct_children_once_per_completion() {
        let cache = SessionCache::default();
        cache.begin("child", Some("parent"), no_hints).complete();
        cache
            .begin("grandchild", Some("child"), no_hints)
            .complete();
        cache.begin("sibling", Some("parent"), no_hints).complete();
        cache
            .begin("unrelated", Some("another-parent"), no_hints)
            .complete();

        advance(Duration::from_secs(3600)).await;
        let (parent, hints) = arrive(&cache, "parent", None);
        assert_eq!(hints, ["child", "sibling"]);
        cache.begin("parent", None, no_hints).complete();
        let (child, hints) = arrive(&cache, "child", Some("parent"));
        assert_eq!(hints, ["grandchild"]);
        child.complete();
        parent.complete();
        assert_eq!(arrive(&cache, "parent", None).1, ["child"]);
        assert_eq!(arrive(&cache, "another-parent", None).1, ["unrelated"]);
    }

    #[test]
    fn active_requests_protect_a_child_and_only_completion_rearms_its_hint() {
        let cache = SessionCache::default();
        let child = cache.begin("child", Some("parent"), no_hints);
        let root = cache.begin("child", None, no_hints);
        child.complete();
        cache.begin("parent", None, no_hints).complete();
        drop(root);

        let reactivated = cache.begin("child", Some("parent"), no_hints);
        cache.begin("parent", None, no_hints).complete();
        drop(reactivated);
        assert_eq!(arrive(&cache, "parent", None).1, ["child"]);
        drop(cache.begin("child", Some("parent"), no_hints));
        cache.begin("parent", None, no_hints).complete();
    }

    #[tokio::test(start_paused = true)]
    async fn parent_and_timeout_consume_each_idle_child_once() {
        let cache = SessionCache::with_idle_timeout(Duration::from_secs(7));
        cache.begin("due", Some("p"), no_hints).complete();
        cache.begin("other", Some("q"), no_hints).complete();
        advance(Duration::from_secs(6)).await;
        cache.begin("young", Some("p"), no_hints).complete();
        advance(Duration::from_secs(1)).await;
        assert_eq!(arrive(&cache, "p", None).1, ["due", "young", "other"]);
        advance(Duration::from_secs(7)).await;
        cache.begin("q", None, no_hints).complete();
        cache.begin("p", None, no_hints).complete();
    }

    #[tokio::test(start_paused = true)]
    async fn a_revisit_cancels_expiry_until_the_last_request_succeeds() {
        let delay = Duration::from_secs(5);
        let cache = SessionCache::with_idle_timeout(delay);
        cache.begin("c", Some("p"), no_hints).complete();
        advance(delay).await;
        let revisit = cache.begin("c", Some("p"), no_hints);
        cache.begin("c", Some("p"), no_hints).complete();
        advance(delay).await;
        cache.begin("p", None, no_hints).complete();
        drop(revisit);
        advance(delay).await;
        cache.begin("unrelated", None, no_hints).complete();
        assert_eq!(arrive(&cache, "p", None).1, ["c"]);

        cache.begin("c", Some("p"), no_hints).complete();
        advance(Duration::from_secs(2)).await;
        cache.begin("c", Some("p"), no_hints).complete();
        advance(Duration::from_secs(3)).await;
        cache.begin("unrelated", None, no_hints).complete();
        advance(Duration::from_secs(2)).await;
        assert_eq!(arrive(&cache, "unrelated", None).1, ["c"]);
        cache.begin("p", None, no_hints).complete();
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_skips_evicted_pairs_and_keeps_admitting_new_children() {
        let delay = Duration::from_secs(1);
        let cache = SessionCache::with_idle_timeout(delay);
        // Evicting an old pair must not cancel the same child's newer timeout.
        cache.begin("1", Some("old"), no_hints).complete();
        cache.begin("evicted", Some("p"), no_hints).complete();
        let busy = cache.begin("busy", Some("p"), no_hints);
        cache.begin("busy", Some("p"), no_hints).complete();
        let limit = MAX_ASSOCIATIONS.get();
        for i in 1..limit {
            cache.begin(&i.to_string(), Some("p"), no_hints).complete();
        }
        advance(delay).await;
        let hints = arrive(&cache, "unrelated", None).1;
        assert_eq!(hints, (1..limit).map(|i| i.to_string()).collect::<Vec<_>>());
        busy.complete();
        advance(delay).await;
        assert_eq!(arrive(&cache, "unrelated", None).1, ["busy"]);
        cache.begin("p", None, no_hints).complete();
    }

    #[test]
    fn history_limit_evicts_the_least_recent_parent_child_pair() {
        let cache = SessionCache::default();
        let limit = MAX_ASSOCIATIONS.get();
        for i in 0..limit {
            cache
                .begin("child", Some(&format!("parent-{i}")), no_hints)
                .complete();
        }
        cache.begin("child", Some("parent-0"), no_hints).complete();
        cache.begin("new", Some("new-parent"), no_hints).complete();
        cache.begin("parent-1", None, no_hints).complete();
        assert_eq!(arrive(&cache, "parent-0", None).1, ["child"]);
        assert_eq!(arrive(&cache, "new-parent", None).1, ["new"]);
    }
}
