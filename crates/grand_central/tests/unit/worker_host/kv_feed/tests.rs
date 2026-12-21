use std::sync::Arc;

use smg_worker::{kv_events::KvEventCollector, registry::Generation};

use super::KvFeed;
use crate::worker_host::KvHost;

mod partitions;
mod stream_recovery;

impl<G: Generation> KvFeed<G> {
    pub(crate) fn collector(&self) -> &Arc<KvEventCollector<KvHost<G>>> {
        &self.collector
    }
}
