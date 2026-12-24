use std::sync::Arc;

use smg_grpc_client::engine_port::GrpcConnector;
use smg_worker::{
    connection::{
        engine::EngineConnector,
        http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
    },
    health::overload::OverloadThresholds,
    registry::WorkerRegistry,
};

use crate::{
    engine::CacheIndexes,
    store::MemoryStore,
    worker_host::{EventIndexes, KvTables, Members, Objects, SentTrees},
};

pub(crate) const REQUEST_TIMEOUT_SECS: u64 = 30;

/// Matches the worker crate's client; with no bound a connection to a worker that left stays pooled
/// while any other row holds the shared client.
const POOL_IDLE_TIMEOUT_SECS: u64 = 90;

pub(crate) fn http_clients(
    client_identity: Option<Vec<u8>>,
    ca_certificates: Vec<Vec<u8>>,
) -> WorkerHttpClientCache {
    WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity,
        ca_certificates,
        upstream_http2: false,
        request_timeout_secs: REQUEST_TIMEOUT_SECS,
        pool_idle_timeout_secs: POOL_IDLE_TIMEOUT_SECS,
    })
}

/// It has no debug text: `credential` is a worker key.
#[derive(Default)]
pub(crate) struct FoundDial {
    pub(crate) credential: Option<String>,
    pub(crate) clients: Option<Arc<WorkerHttpClientCache>>,
    pub(crate) grpc_connector: Option<Arc<dyn EngineConnector>>,
}

/// An object's status leads its row's, and a decision reads status on the object.
pub(crate) struct WorkerObjects {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    tables: Arc<KvTables>,
    trees: Arc<SentTrees>,
}

impl WorkerObjects {
    pub(crate) fn stating(
        store: Arc<MemoryStore>,
        overload: OverloadThresholds,
        found: FoundDial,
    ) -> Self {
        Self::build(store, Arc::new(GrpcConnector), overload, found)
    }

    pub(crate) fn with_connector(
        store: Arc<MemoryStore>,
        connector: Arc<dyn EngineConnector>,
        overload: OverloadThresholds,
        mut found: FoundDial,
    ) -> Self {
        found.grpc_connector = None;
        Self::build(store, connector, overload, found)
    }

    fn build(
        store: Arc<MemoryStore>,
        connector: Arc<dyn EngineConnector>,
        overload: OverloadThresholds,
        found: FoundDial,
    ) -> Self {
        let tables = Arc::new(KvTables::default());
        let trees = Arc::new(SentTrees::default());
        let objects = Objects::new(Arc::new(WorkerRegistry::new()))
            .with_connector(connector)
            .with_host_local_unchecked()
            .with_overload_thresholds(overload)
            .with_kv_tables(Arc::clone(&tables))
            .with_sent_trees(Arc::clone(&trees))
            .numbering_wires();
        let objects = match found.grpc_connector {
            Some(connector) => objects.with_found_connector(connector),
            None => objects,
        };
        let objects = match found.credential {
            Some(key) => objects.with_found_credential(key),
            None => objects,
        };
        let objects = match found.clients {
            Some(clients) => objects.with_found_http_clients(clients),
            None => objects,
        };
        let own = Arc::new(http_clients(None, Vec::new()));
        let objects = Arc::new(objects.with_http_clients(own));
        // The first reader a store is given stays: a store has one holder. A second holder built
        // over it keeps objects that no lease of the store counts on.
        let counts = Arc::clone(&objects);
        let _ = store.counted_by(move |row| counts.count_of(row));
        let holder = Arc::downgrade(&objects);
        let owner = move |id: &_| holder.upgrade()?.standing(id).map(|at| at.row);
        let _ = objects.idle.owner.set(Box::new(owner));
        Self {
            store,
            objects,
            tables,
            trees,
        }
    }

    pub(crate) fn store(&self) -> Arc<MemoryStore> {
        Arc::clone(&self.store)
    }

    pub(crate) fn kv_tables(&self) -> Arc<KvTables> {
        Arc::clone(&self.tables)
    }

    pub(crate) fn cache_indexes(&self) -> Arc<dyn CacheIndexes> {
        Arc::new(EventIndexes::new(
            Arc::clone(&self.tables),
            &self.objects,
            Arc::clone(&self.trees),
        ))
    }

    pub(crate) fn holder(&self) -> Arc<Objects<Members>> {
        Arc::clone(&self.objects)
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/worker_objects/holder/tests.rs"]
pub(crate) mod tests;
