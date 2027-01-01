use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use futures::{future::BoxFuture, FutureExt};
use tokio::{runtime::Handle, task::JoinHandle};
use tracing::warn;

use crate::{
    config::RlConfig,
    metrics::record_cache_cleanup_failure,
    view::{RlWorkerInfo, RlWorkerView},
};

pub type CacheFlushHook =
    Arc<dyn Fn(Vec<String>) -> BoxFuture<'static, Result<(), String>> + Send + Sync>;
pub(crate) type FlushKey = (String, String, Option<String>);

pub struct RlState {
    pub(crate) view: Arc<dyn RlWorkerView>,
    pub(crate) config: RlConfig,
    pub(crate) flush_hook: OnceLock<CacheFlushHook>,
}

impl RlState {
    /// The control plane owns no HTTP client: HTTP control calls use the worker's control client,
    /// with the control deadline applied per request.
    pub fn new(view: Arc<dyn RlWorkerView>, config: RlConfig) -> Self {
        Self {
            view,
            config,
            flush_hook: OnceLock::new(),
        }
    }

    pub fn set_cache_flush_hook(&self, hook: CacheFlushHook) -> bool {
        self.flush_hook.set(hook).is_ok()
    }

    /// Spawns on the runtime so cleanup outlives a cancelled caller and logs errors or panics.
    pub(crate) fn spawn_flush(
        &self,
        keys: Vec<FlushKey>,
        handle: Option<&Handle>,
    ) -> Option<JoinHandle<()>> {
        let hook = (!keys.is_empty()).then(|| self.flush_hook.get())??;
        let worker_ids: Vec<String> = keys.iter().map(|(id, _, _)| id.clone()).collect();
        let Some(rt) = Handle::try_current().ok().or_else(|| handle.cloned()) else {
            record_cache_cleanup_failure();
            warn!(target: "smg_rl", workers = ?worker_ids, "rl.cache_cleanup_no_runtime");
            return None;
        };
        let (hook, view) = (Arc::clone(hook), Arc::clone(&self.view));
        Some(rt.spawn(async move {
            use std::collections::HashSet;
            let outcome = std::panic::AssertUnwindSafe(async move {
                let mut urls: HashSet<_> = keys.iter().map(|(_, u, _)| u.clone()).collect();
                let dp: HashSet<_> = keys.iter().filter_map(|(_, _, b)| b.as_deref()).collect();
                for base in dp {
                    urls.extend(view.dp_rank_urls(base));
                }
                hook(urls.into_iter().collect()).await
            })
            .catch_unwind()
            .await;
            let err = match outcome {
                Ok(Ok(())) => return,
                Ok(Err(e)) => e,
                Err(_) => "cache flush hook panicked".to_owned(),
            };
            record_cache_cleanup_failure();
            warn!(target: "smg_rl", error = %err, workers = ?worker_ids, "rl.cache_cleanup_failed");
        }))
    }
}

/// Collects flush keys from dispatched calls and spawns cleanup on drop if cancelled mid-flight.
pub(crate) struct FlushCollector<'a> {
    state: &'a RlState,
    keys: Mutex<Vec<FlushKey>>,
    handle: Option<Handle>,
}

#[must_use = "dropping the guard pushes its flush key; bind it across the engine call"]
pub(crate) struct FlushGuard<'a, 's>(Option<(&'a FlushCollector<'s>, FlushKey)>);

impl<'a> FlushCollector<'a> {
    pub(crate) fn new(state: &'a RlState) -> Self {
        Self {
            state,
            keys: Mutex::new(Vec::new()),
            handle: Handle::try_current().ok(),
        }
    }

    pub(crate) fn push_keys(&self, keys: impl IntoIterator<Item = FlushKey>) {
        let mut locked = self.keys.lock().unwrap_or_else(PoisonError::into_inner);
        locked.extend(keys);
    }

    fn take_keys(&mut self) -> Vec<FlushKey> {
        std::mem::take(self.keys.get_mut().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) async fn finish(mut self) {
        let keys = self.take_keys();
        let Some(task) = self.state.spawn_flush(keys, self.handle.as_ref()) else {
            return;
        };
        if let Err(error) = task.await {
            record_cache_cleanup_failure();
            warn!(target: "smg_rl", %error, "rl.cache_cleanup_task_failed");
        }
    }
}

impl Drop for FlushCollector<'_> {
    fn drop(&mut self) {
        let keys = self.take_keys();
        let _ = self.state.spawn_flush(keys, self.handle.as_ref());
    }
}

impl<'a, 's> FlushGuard<'a, 's> {
    pub(crate) fn arm(collector: Option<&'a FlushCollector<'s>>, w: &RlWorkerInfo) -> Self {
        Self(collector.map(|c| {
            let dp = w.is_dp_aware.then(|| w.base_url.clone());
            (c, (w.id.clone(), w.url.clone(), dp))
        }))
    }

    pub(crate) fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for FlushGuard<'_, '_> {
    fn drop(&mut self) {
        if let Some((c, key)) = self.0.take() {
            c.keys
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(key);
        }
    }
}
