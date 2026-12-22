use std::sync::Arc;

use async_trait::async_trait;

use crate::{
    config::RlConfig,
    view::{RlWorkerInfo, RlWorkerView},
};

#[async_trait]
pub trait RlCacheClear: Send + Sync {
    async fn clear_cache_for_workers(&self, worker_urls: Vec<String>) -> Result<(), String>;

    fn needs_clear(&self) -> bool {
        true
    }

    /// Whether `needs_clear` can flip from false to true for `worker` while a control call is in
    /// flight.
    fn may_activate_clear(&self, _worker: &RlWorkerInfo) -> bool {
        false
    }
}

pub struct RlState {
    pub(crate) view: Arc<dyn RlWorkerView>,
    pub(crate) config: RlConfig,
    pub(crate) cache_clear: Option<Arc<dyn RlCacheClear>>,
}

impl RlState {
    /// The control plane owns no HTTP client: HTTP control calls use the worker's control client,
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
}
