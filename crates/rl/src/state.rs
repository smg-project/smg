use std::sync::Arc;

use async_trait::async_trait;

use crate::{config::RlConfig, view::RlWorkerView};

#[async_trait]
pub trait RlCacheClear: Send + Sync {
    async fn clear_cache_for_workers(&self, worker_urls: Vec<String>);
}

pub struct RlState {
    pub(crate) view: Arc<dyn RlWorkerView>,
    pub(crate) config: RlConfig,
    pub(crate) cache_clear: Option<Arc<dyn RlCacheClear>>,
}

impl RlState {
    /// The control plane owns no HTTP client: every call goes through the worker's control client,
    /// with the control deadline applied per request.
    pub fn new(view: Arc<dyn RlWorkerView>, config: RlConfig) -> Self {
        Self {
            view,
            config,
            cache_clear: None,
        }
    }

    pub fn with_cache_clear(mut self, hook: Arc<dyn RlCacheClear>) -> Self {
        self.cache_clear = Some(hook);
        self
    }

    pub(crate) async fn clear_cache_for_workers(&self, worker_urls: Vec<String>) {
        if worker_urls.is_empty() {
            return;
        }
        if let Some(hook) = &self.cache_clear {
            hook.clear_cache_for_workers(worker_urls).await;
        }
    }
}
