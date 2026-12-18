//! The holder of the replica's worker objects over the controller's store.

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

/// Timeout in seconds of a request the replica sends a worker: the total of each client built by
/// [`http_clients`], and what a registration states for a request of its own.
pub(crate) const REQUEST_TIMEOUT_SECS: u64 = 30;

/// Seconds a pooled connection of the replica's clients may idle, as the worker crate's own
/// client sets it. With no bound a connection to a worker that left stays pooled while any other
/// row holds the shared client.
const POOL_IDLE_TIMEOUT_SECS: u64 = 90;

/// A cache of the HTTP clients the replica dials workers with. `client_identity` and
/// `ca_certificates` are its TLS settings. A client's total timeout is [`REQUEST_TIMEOUT_SECS`];
/// a pooled connection idles at most [`POOL_IDLE_TIMEOUT_SECS`]. The clients are not built for
/// HTTP/2 upstreams.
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

/// What the replica's start gives the object of each row its discovery made, and of no other
/// row. It has no debug text: it holds the key.
#[derive(Default)]
pub(crate) struct FoundDial {
    /// The worker key the object calls its worker with.
    pub(crate) credential: Option<String>,
    /// The HTTP clients the object dials with: they present the start's
    /// client identity and trust its private CAs.
    pub(crate) clients: Option<Arc<WorkerHttpClientCache>>,
}

/// The replica's worker objects: their holder and the store their rows stand in.
///
/// The holder alone writes the registry it builds. Each object connects through the holder's
/// connector: the engine clients' gRPC connector, or the one a bind states
/// ([`Self::with_connector`]). A worker of the host-local wire has no connection here. The
/// replica cannot dial a row that one gateway alone reaches: such a row's object is built with
/// its checks off, and no probe is sent to it.
/// The service runs the load monitor ([`load_monitor`](crate::worker_host::load_monitor)) while
/// the replica leads, and it writes each verdict on the worker's object.
///
/// # Invariants
/// - Overload thresholds, one set a worker: an engine's object states its row's over the start's
///   default ([`Config::worker_overload`](crate::service::controller::Config::worker_overload));
///   an external row's object its row's alone. The start's apply while the document in force
///   leaves its overload switch on; where every binding switches it off, an engine's row states
///   its own alone ([`Objects::state_overload_switch`]).
/// - An object's status leads its row's, and a decision reads status on the object. While the
///   replica leads, a probe's outcome, a connect signal and a drain are written on the object and
///   the store is told. While it follows, the holder lays each status its leader's log tells, so
///   it follows no log of its own store.
/// - The object of a row the replica's discovery made (one the leader's own pass wrote, or one a
///   standby applies from its leader's log) is called with the worker key the start gave, where
///   it gave one. No row holds the key, so a replica started without it builds those objects
///   with none. The same holds for the client identity and private CAs such an object dials with.
/// - The object of every other HTTP-dialing row takes the client of the replica's own cache,
///   which holds no identity and no private CA ([`http_clients`]); so does a discovery-made row
///   where the start gave neither. Those rows then hold one client and one pool, which the first
///   such row's lay builds inside its write. Where the start gave an identity or a CA they hold
///   two. An object builds a client of its own, at its first poll, only where the clients it is
///   handed build none.
/// - A lease on file counts on its worker's object. The store keeps no count of its own: it is
///   given the holder once, as the reader of its workers' counts ([`MemoryStore::counted_by`],
///   [`Objects::count_of`]).
pub(crate) struct WorkerObjects {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    /// The KV tables the holder was handed, kept beside it: a reader of the
    /// replica's tables is handed these, the ones its feed writes.
    tables: Arc<KvTables>,
    /// The replica's trees of sent prompts, handed to the holder too: the engine is lent these,
    /// and the holder takes a worker that left out of them.
    trees: Arc<SentTrees>,
}

impl WorkerObjects {
    /// The objects of `store`'s rows, none built yet: the write that makes a row lays its object.
    /// `overload` is what an engine's row's object states for each signal its row names none for:
    /// the start's. `found` is what the start gives for the workers its discovery finds. Objects
    /// connect through the engine clients' gRPC connector.
    pub(crate) fn stating(
        store: Arc<MemoryStore>,
        overload: OverloadThresholds,
        found: FoundDial,
    ) -> Self {
        Self::with_connector(store, Arc::new(GrpcConnector), overload, found)
    }

    /// [`Self::stating`] with `connector` making each object's engine
    /// connection: the one a host's bind states
    /// ([`Controller::bind_dialing`](crate::service::controller::Controller::bind_dialing)).
    /// The discovery's registrations ask the holder for it, so they dial
    /// through it too.
    pub(crate) fn with_connector(
        store: Arc<MemoryStore>,
        connector: Arc<dyn EngineConnector>,
        overload: OverloadThresholds,
        found: FoundDial,
    ) -> Self {
        // The KV tables are the replica's own, made once: the holder states its rows to them and
        // the feed writes them.
        let tables = Arc::new(KvTables::default());
        // So are its trees of sent prefixes: told of a row that leaves, and lent to the engine.
        let trees = Arc::new(SentTrees::default());
        let objects = Objects::new(Arc::new(WorkerRegistry::new()))
            .with_connector(connector)
            .with_host_local_unchecked()
            .with_overload_thresholds(overload)
            .with_kv_tables(Arc::clone(&tables))
            .with_sent_trees(Arc::clone(&trees))
            .numbering_wires();
        let objects = match found.credential {
            Some(key) => objects.with_found_credential(key),
            None => objects,
        };
        let objects = match found.clients {
            Some(clients) => objects.with_found_http_clients(clients),
            None => objects,
        };
        // The replica's own clients (no client identity, no private CA): the object of every other
        // HTTP-dialing row takes its client here, so those rows hold one client and one pool.
        let own = Arc::new(http_clients(None, Vec::new()));
        let objects = Arc::new(objects.with_http_clients(own));
        // The first reader a store is given stays: a store has one holder. A second holder built
        // over it keeps objects that no lease of the store counts on.
        let counts = Arc::clone(&objects);
        let _ = store.counted_by(move |row| counts.count_of(row));
        Self {
            store,
            objects,
            tables,
            trees,
        }
    }

    /// The store the objects' rows stand in.
    pub(crate) fn store(&self) -> Arc<MemoryStore> {
        Arc::clone(&self.store)
    }

    /// The replica's KV tables: the ones the holder was handed at its build.
    pub(crate) fn kv_tables(&self) -> Arc<KvTables> {
        Arc::clone(&self.tables)
    }

    /// The indexes of cache events the replica's engine reads: its KV
    /// tables' own, a worker found by its address among the worker objects.
    /// With them the engine is lent the replica's trees of sent prefixes.
    /// The store is lent them once, at the controller's build.
    pub(crate) fn cache_indexes(&self) -> Arc<dyn CacheIndexes> {
        Arc::new(EventIndexes::new(
            Arc::clone(&self.tables),
            &self.objects,
            Arc::clone(&self.trees),
        ))
    }

    /// The holder shared with readers of the replica's worker objects.
    pub(crate) fn holder(&self) -> Arc<Objects<Members>> {
        Arc::clone(&self.objects)
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/worker_objects/holder/tests.rs"]
pub(crate) mod tests;
