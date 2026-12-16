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

/// The timeout of a request the replica sends a worker, in seconds: the
/// total of each client its caches build ([`http_clients`]), and what a
/// registration states for a request of its own.
pub(crate) const REQUEST_TIMEOUT_SECS: u64 = 30;

/// How long a pooled connection of the replica's clients may idle, in
/// seconds: what the worker crate's own client gives one. The replica's
/// HTTP rows share a client, so with no bound a connection to a worker
/// that left would stay in the pool while any other row held the client.
const POOL_IDLE_TIMEOUT_SECS: u64 = 90;

/// A cache of the HTTP clients the replica dials workers with, under the
/// replica's settings, which stand here once. `client_identity` and
/// `ca_certificates` are its TLS settings. A client's total timeout is
/// [`REQUEST_TIMEOUT_SECS`], and a pooled connection idles for
/// [`POOL_IDLE_TIMEOUT_SECS`] at most. The clients are not built for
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

/// What the replica's start gives the object of each row its discovery
/// made, and of no other row. It has no debug text: it holds the key.
#[derive(Default)]
pub(crate) struct FoundDial {
    /// The worker key the object calls its worker with.
    pub(crate) credential: Option<String>,
    /// The HTTP clients the object dials with: they present the start's
    /// client identity and trust its private CAs.
    pub(crate) clients: Option<Arc<WorkerHttpClientCache>>,
}

/// The replica's worker objects: their holder and the store their rows
/// stand in. The registry is built here, and the holder alone
/// writes it. Each object connects to its engine through the holder's
/// connector: the engine clients' gRPC connector, or the one a controller's
/// bind states in its place ([`Self::with_connector`]). A worker of the
/// host-local wire has no connection here. The replica cannot dial a row
/// that one gateway alone reaches: such a row's object is built with its
/// checks off, and no probe is sent to it.
///
/// The object of an engine's row states its row's overload thresholds over
/// the program's default, which the controller's start states
/// ([`Config::worker_overload`](crate::service::controller::Config::worker_overload)),
/// and an external row's object its row's alone: what a load monitor over
/// the registry judges the worker by
/// ([`load_monitor`](crate::worker_host::load_monitor)). One set a worker:
/// a registration's own values, each over the start's for an engine's
/// worker. The start's are stated while the document in force leaves its
/// overload switch on, and an engine's row states its own alone where
/// every binding switches it off: the document door states the word
/// ([`Objects::state_overload_switch`]).
/// The service runs that monitor while the replica leads, and it writes
/// each verdict on the worker's object.
///
/// An object's status leads its row's. A decision reads a worker's status
/// on its object. While the replica leads, a probe's outcome, a connect
/// signal and a drain are written on the object, and the store is told.
/// While it follows, the holder lays each status its leader's log tells.
/// So the holder follows no log of its own store.
///
/// The object of a row the replica's discovery made is called with the
/// worker key the replica's start gave, where it gave one: a row the
/// leader's own pass wrote, and a row a standby applies from its leader's
/// log. The key is the start's alone and no row holds it, so a replica
/// started without it builds those objects with none. The same holds for
/// the client identity and the private CAs such an object dials with.
///
/// The object of every other row that dials over HTTP is built with the
/// client of the replica's own cache, which holds no client identity and
/// no private CA ([`http_clients`]). So is the object of a row the
/// discovery made, where the start gave neither. The replica's HTTP rows
/// then hold one client and one pool, which the first such row's lay
/// builds inside its write. Where the start gave an identity or a CA they
/// hold two: the found one and the replica's own. An object builds a
/// client of its own, at its first poll, only where the clients it is
/// handed build none.
///
/// A lease on file counts on its worker's object. The store keeps no count
/// of its own: it is given the holder here, once, as the reader of its
/// workers' counts ([`MemoryStore::counted_by`], [`Objects::count_of`]).
pub(crate) struct WorkerObjects {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    /// The KV tables the holder was handed, kept beside it: a reader of the
    /// replica's tables is handed these, the ones its feed writes.
    tables: Arc<KvTables>,
    /// The replica's trees of the prompts its decisions sent, which the
    /// holder was handed too: the engine is lent these, the ones the
    /// holder takes a worker that left out of.
    trees: Arc<SentTrees>,
}

impl WorkerObjects {
    /// The objects of `store`'s rows, none built yet: the write that makes
    /// a row lays its object. `overload` is the thresholds the object of an
    /// engine's row states for each signal its row names none for: the
    /// start's. `found` is what the replica's start gives for the workers
    /// its discovery finds. Each object connects through the engine
    /// clients' gRPC connector: the stock controller's.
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
        // The KV tables are the replica's own, made here once: the holder
        // states its rows to them and the feed writes them.
        let tables = Arc::new(KvTables::default());
        // So are its trees of sent prefixes: the holder tells them a row
        // that leaves, and the engine is lent them.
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
        // The replica's own clients, with no client identity and no private
        // CA: the object of every other row that dials over HTTP takes its
        // client there, so those rows hold one client and one pool.
        let own = Arc::new(http_clients(None, Vec::new()));
        let objects = Arc::new(objects.with_http_clients(own));
        // The first reader a store is given stays: a store has one holder.
        // A second holder built over the store keeps objects that no lease
        // of the store counts on.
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
