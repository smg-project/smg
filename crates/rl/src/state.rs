use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
};

use futures::future::BoxFuture;

use crate::{config::RlConfig, view::RlWorkerView};

pub type CacheFlushHook = Arc<dyn Fn(Vec<String>) -> BoxFuture<'static, ()> + Send + Sync>;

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

    pub(crate) async fn notify_flush(&self, keys: Vec<(String, Option<String>)>) {
        let Some(hook) = (!keys.is_empty()).then(|| self.flush_hook.get()).flatten() else {
            return;
        };
        let mut urls: HashSet<_> = keys.iter().map(|(u, _)| u.clone()).collect();
        for base in keys
            .iter()
            .filter_map(|(_, b)| b.as_deref())
            .collect::<HashSet<_>>()
        {
            urls.extend(self.view.dp_rank_urls(base));
        }
        hook(urls.into_iter().collect()).await;
    }
}
