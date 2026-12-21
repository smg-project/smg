#[cfg(feature = "discovery")]
use std::collections::HashSet;
use std::sync::Arc;

use smg_worker::{kv_events::KvEventCollector, registry::Generation};
#[cfg(feature = "discovery")]
use tokio::task::JoinSet;

use super::KvFeed;
use crate::worker_host::KvHost;
#[cfg(feature = "discovery")]
use crate::worker_host::Objects;

impl<G: Generation> KvFeed<G> {
    #[cfg(feature = "discovery")]
    pub(crate) fn with_host(objects: Arc<Objects<G>>) -> (Self, Arc<KvHost<G>>) {
        let registry = Arc::clone(objects.registry());
        let host = Arc::new(KvHost::new(Arc::clone(&objects)));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        (
            Self {
                collector,
                registry,
                objects,
                loads: std::sync::OnceLock::new(),
            },
            host,
        )
    }

    pub(crate) fn collector(&self) -> &Arc<KvEventCollector<KvHost<G>>> {
        &self.collector
    }

    #[cfg(feature = "discovery")]
    pub(crate) async fn reconcile_signals_for_test(&self, told: &mut HashSet<String>) {
        let mut removals = JoinSet::new();
        self.reconcile_signals(told, &mut removals).await;
    }

    #[cfg(feature = "discovery")]
    pub(crate) async fn reconcile_for_test(
        &self,
        told: &mut HashSet<String>,
        removals: &mut JoinSet<()>,
    ) {
        self.reconcile(told, removals).await;
    }
}
