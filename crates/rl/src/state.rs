use std::sync::Arc;

use crate::{config::RlConfig, view::RlWorkerView};

pub struct RlState {
    pub(crate) view: Arc<dyn RlWorkerView>,
    pub(crate) config: RlConfig,
}

impl RlState {
    /// The control plane owns no HTTP client: every call goes through the worker's control client,
    /// with the control deadline applied per request.
    pub fn new(view: Arc<dyn RlWorkerView>, config: RlConfig) -> Self {
        Self { view, config }
    }
}
