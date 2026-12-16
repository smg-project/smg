//! Direct-child cache eviction hints for a single TokenSpeed connection.

use std::{
    collections::{BTreeSet, HashMap},
    num::NonZeroUsize,
    sync::{Arc, Mutex, PoisonError},
};

use lru::LruCache;

// TokenSpeed accepts at most 4096 session IDs in one demote_sessions call.
const MAX_ASSOCIATIONS: NonZeroUsize = NonZeroUsize::new(4096).unwrap();

#[derive(Debug, Default)]
pub(crate) struct SessionCache {
    state: Arc<Mutex<State>>,
}

#[derive(Debug)]
struct State {
    active: HashMap<Arc<str>, usize>,
    // Index successful completions in both directions needed by the router:
    // by parent for arrivals, and by recency for bounded retention.
    children: HashMap<Arc<str>, BTreeSet<Arc<str>>>,
    recent: LruCache<(Arc<str>, Arc<str>), ()>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            active: HashMap::new(),
            children: HashMap::new(),
            recent: LruCache::sparse(MAX_ASSOCIATIONS),
        }
    }
}

impl State {
    fn remember(&mut self, parent: &Arc<str>, child: &Arc<str>) {
        let pair = (Arc::clone(parent), Arc::clone(child));
        if self.recent.get(&pair).is_some() {
            return;
        }
        if let Some(((old_parent, old_child), ())) = self.recent.push(pair, ()) {
            if let Some(children) = self.children.get_mut(&old_parent) {
                children.remove(&old_child);
                if children.is_empty() {
                    self.children.remove(&old_parent);
                }
            }
        }
        self.children
            .entry(Arc::clone(parent))
            .or_default()
            .insert(Arc::clone(child));
    }

    fn take_idle_children(&mut self, parent: &Arc<str>) -> Vec<String> {
        let mut idle = Vec::new();
        if let Some(children) = self.children.get_mut(parent) {
            children.retain(|child| {
                if self.active.contains_key(child) {
                    return true;
                }
                self.recent.pop(&(Arc::clone(parent), Arc::clone(child)));
                idle.push(child.to_string());
                false
            });
            if children.is_empty() {
                self.children.remove(parent);
            }
        }
        idle
    }
}

/// One physical request, including a root with no parent.
#[derive(Debug)]
pub(crate) struct SessionUse {
    state: Arc<Mutex<State>>,
    id: Arc<str>,
    parent: Option<Arc<str>>,
    completed: bool,
}

impl SessionCache {
    /// Register activity and enqueue hints for this session's idle children.
    /// The callback enqueues synchronously under the admission lock so a new
    /// child request cannot overtake a hint for that child.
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
        *state.active.entry(Arc::clone(&usage.id)).or_default() += 1;
        let idle = state.take_idle_children(&usage.id);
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
        if let Some(count) = state.active.get_mut(&self.id) {
            *count -= 1;
            if *count == 0 {
                state.active.remove(&self.id);
            }
        }
        if self.completed {
            if let Some(parent) = &self.parent {
                state.remember(parent, &self.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // An empty batch must never reach the control queue.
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

    #[test]
    fn a_parent_demotes_only_its_idle_direct_children_once_per_completion() {
        let cache = SessionCache::default();
        cache.begin("child", Some("parent"), no_hints).complete();
        cache
            .begin("grandchild", Some("child"), no_hints)
            .complete();
        cache.begin("sibling", Some("parent"), no_hints).complete();
        cache
            .begin("unrelated", Some("another-parent"), no_hints)
            .complete();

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

    #[test]
    fn history_limit_evicts_the_least_recent_parent_child_pair() {
        let cache = SessionCache::default();
        let limit = MAX_ASSOCIATIONS.get();
        for i in 0..limit {
            cache
                .begin("child", Some(&format!("parent-{i}")), no_hints)
                .complete();
        }
        // Refresh the oldest association before exceeding the bound.
        cache.begin("child", Some("parent-0"), no_hints).complete();
        cache.begin("new", Some("new-parent"), no_hints).complete();
        cache.begin("parent-1", None, no_hints).complete();
        assert_eq!(arrive(&cache, "parent-0", None).1, ["child"]);
        assert_eq!(arrive(&cache, "new-parent", None).1, ["new"]);
    }
}
