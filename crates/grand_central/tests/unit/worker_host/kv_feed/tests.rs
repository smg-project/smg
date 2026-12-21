use std::{collections::HashSet, sync::Arc};

use smg_worker::{kv_events::KvEventCollector, registry::Generation};
use tokio::task::JoinSet;

use super::KvFeed;
use crate::worker_host::KvHost;

impl<G: Generation> KvFeed<G> {
    pub(crate) fn collector(&self) -> &Arc<KvEventCollector<KvHost<G>>> {
        &self.collector
    }

    pub(crate) async fn reconcile_signals_for_test(&self, told: &mut HashSet<String>) {
        self.reconcile_signals(told).await;
    }

    pub(crate) async fn reconcile_for_test(
        &self,
        told: &mut HashSet<String>,
        removals: &mut JoinSet<()>,
    ) {
        self.reconcile(told, removals).await;
    }
}
