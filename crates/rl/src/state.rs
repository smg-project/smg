use std::sync::{Arc, OnceLock};

use futures::{future::BoxFuture, FutureExt};
use tokio::{runtime::Handle, task::JoinHandle};
use tracing::warn;

use crate::{config::RlConfig, metrics::record_cache_cleanup_failure, view::RlWorkerView};

pub type CacheFlushHook =
    Arc<dyn Fn(Vec<String>) -> BoxFuture<'static, Result<(), String>> + Send + Sync>;
pub(crate) type FlushKey = (String, Option<String>);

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
    pub(crate) fn spawn_flush(&self, keys: Vec<FlushKey>) -> Option<JoinHandle<()>> {
        let hook = (!keys.is_empty()).then(|| self.flush_hook.get())??;
        let (hook, view) = (Arc::clone(hook), Arc::clone(&self.view));
        Some(Handle::try_current().ok()?.spawn(async move {
            use std::collections::HashSet;
            let fallback: Vec<String> = keys.iter().map(|(u, _)| u.clone()).collect();
            let outcome = std::panic::AssertUnwindSafe(async move {
                let mut urls: HashSet<_> = keys.iter().map(|(u, _)| u.clone()).collect();
                let dp: HashSet<_> = keys.iter().filter_map(|(_, b)| b.as_deref()).collect();
                for base in dp {
                    urls.extend(view.dp_rank_urls(base));
                }
                let urls: Vec<String> = urls.into_iter().collect();
                let res = hook(urls.clone()).await;
                (urls, res)
            })
            .catch_unwind()
            .await;
            let (workers, err) = match outcome {
                Ok((_, Ok(()))) => return,
                Ok((urls, Err(e))) => (urls, e),
                Err(_) => (fallback, "cache flush hook panicked".to_owned()),
            };
            record_cache_cleanup_failure();
            warn!(target: "smg_rl", error = %err, ?workers, "rl.cache_cleanup_failed");
        }))
    }

    pub(crate) async fn finish_flush(&self, keys: Vec<FlushKey>) {
        let Some(task) = self.spawn_flush(keys) else {
            return;
        };
        if let Err(error) = task.await {
            record_cache_cleanup_failure();
            warn!(target: "smg_rl", %error, "rl.cache_cleanup_task_failed");
        }
    }
}
