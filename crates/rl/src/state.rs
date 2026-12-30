use std::sync::{Arc, OnceLock};

use futures::future::BoxFuture;
use tokio::{runtime::Handle, task::JoinHandle};

use crate::{config::RlConfig, view::RlWorkerView};

pub type CacheFlushHook = Arc<dyn Fn(Vec<String>) -> BoxFuture<'static, ()> + Send + Sync>;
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

    /// Spawns on the runtime so a late caller cancel cannot skip clearing emptied caches.
    pub(crate) fn spawn_flush(&self, keys: Vec<FlushKey>) -> Option<JoinHandle<()>> {
        let hook = (!keys.is_empty()).then(|| self.flush_hook.get())??;
        let (hook, view) = (Arc::clone(hook), Arc::clone(&self.view));
        Some(Handle::try_current().ok()?.spawn(async move {
            use std::collections::HashSet;
            let dp: HashSet<_> = keys.iter().filter_map(|(_, b)| b.as_deref()).collect();
            let mut urls: HashSet<_> = keys.iter().map(|(u, _)| u.clone()).collect();
            if !dp.is_empty() {
                urls.extend(
                    view.list().into_iter().filter_map(|w| {
                        (w.is_dp_aware && dp.contains(&*w.base_url)).then_some(w.url)
                    }),
                );
            }
            hook(urls.into_iter().collect()).await;
        }))
    }
}
