//! The standalone controller and the gateway's `elected` mode share this run loop.
//! Call [`Controller::bind`] before [`Controller::serve`]. Port `0` requests an ephemeral
//! port, subject to the replication restriction on `serve`.
//!
//! Gateways open `Session` and `Decide` streams and watch worker rows. Dedicated threads
//! decide requests. Control calls to register workers check the leader's fence directly.
//! The worker host feeds cache events. [`Controller::loads`] exposes the snapshots that
//! deciding threads read. The store holds no load rows.
//!
//! Choose at most one spec source before serving.
//! - [`Controller::spec_file`] supports `GetPolicySpec` and dry runs of `ApplyPolicySpec`.
//! - [`Controller::spec_store`] supports persistent applies and rollback.
//! - Without either, an embedding host can call [`MemoryStore::apply`] through
//!   [`Controller::store`]. There are no spec calls, file watch or spec metrics.
//!
//! With a source, the host must apply through that source alone. Direct store applies
//! check only for stale generation numbers.
//!
//! Admission uses the full budget for each limit across all gateways at decision time,
//! ignoring `share`. Under `enforce`, a request that would wait is shed as at the cap unless
//! its gateway says it can hold requests. In that case it gets a ticket and learns its
//! turn on `Session`. This includes `epd`, whose encode frame takes the pair's admission step.
//! The gateway answers the request. Controller decisions carry no refusal status or
//! headers, so validation rejects an explicit `refusal` block on an enabled admission.

pub(crate) mod admin;
pub(crate) mod config;
mod decide;
mod decision_slots;
mod floor;
mod frame_decision;
mod frame_loads;
mod frame_request;
mod gateway_places;
mod gateways;
mod hello_pages;
mod lease_words;
mod lifecycle;
pub(crate) mod metrics;
pub(crate) mod policy;
mod principal;
pub(crate) mod readiness;
mod replication;
mod run;
mod service;
mod session;
mod settings;
mod snapshot;
pub(crate) use crate::document::operator::{spec_store, SpecRejected};
pub(crate) mod tls;
pub(crate) mod wire;
pub(crate) mod workers;

use std::{
    convert::Infallible, future::Future, io, net::SocketAddr, path::PathBuf, pin::pin, sync::Arc,
};

use axum::serve::{ListenerExt as _, TapIo};
use smg_worker::{connection::engine::EngineConnector, load::state::LoadReceiver};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::watch,
    task::{JoinError, JoinSet},
    time::timeout,
};
use tonic::transport::{server::TcpIncoming, ClientTlsConfig, Server};
use tonic_health::{server::HealthReporter, ServingStatus};
use tracing::{error, info, warn};

pub(crate) use self::admin::VERSION;
#[cfg(feature = "discovery")]
use self::workers::discovery;
pub use self::{
    admin::Version,
    config::{Config, ConfigError, DiscoverySettings, Listener, Scope, Tls},
    readiness::{Readiness, State},
    replication::election::{ElectionConfig, LeaseError, LeasePlace},
    run::{run, run_dialing},
    spec_store::StoreRefused,
    tls::TlsError,
};
use self::{
    principal::Layer,
    readiness::Phase,
    replication::{
        election::ElectionObservation,
        standby::{Lag, LagWriter, Standby},
    },
    service::{Service, Shared},
    spec_store::SpecStore,
    workers::worker_objects,
};
// Keep these paths and doc pages for hosts. Builds without a controller use `service::protocol`.
#[doc(inline)]
pub use crate::service::protocol::{PRINCIPAL_ENTRY, PROTOCOL_FLOOR, PROTOCOL_VERSION};
use crate::{
    document::operator::spec_file::SpecFile,
    service::{
        elector::{Elector, Fence},
        protocol::{ANSWER_WAIT, KEEPALIVE},
    },
    stages::registry::StageRegistry,
    store::MemoryStore,
    worker_host::{KvFeed, KvTables, Members, Objects},
};

pub(crate) const PROTOCOL_PACKAGE: &str = "smg.policy.v1";

/// gRPC health name shared by all three scopes. It starts `NOT_SERVING` on every listener.
/// Only control listeners that assign a principal report `SERVING`, and only while leading.
pub const SERVICE_NAME: &str = "smg.policy.v1.GrandCentral";

/// A controller with its listeners bound and nothing served yet.
pub struct Controller {
    config: Config,
    catalog: Arc<StageRegistry>,
    phase: watch::Sender<Phase>,
    readiness: Readiness,
    metrics: Arc<metrics::Metrics>,
    elector: Elector,
    fence: Arc<Fence>,
    /// The election's sight of the lease, written by its thread.
    standing: watch::Sender<ElectionObservation>,
    /// The drain signals listeners and background tasks once. `Shared::stop` reaches `Decide`.
    stop: watch::Sender<bool>,
    /// [`tell_role`] takes the sole sender. `Shared::role` receives the term, if any.
    role: watch::Sender<Option<u64>>,
    store: Arc<MemoryStore>,
    shared: Arc<Shared>,
    /// Only the standby writes lag. Without one, the sender goes unused.
    lag: LagWriter,
    spec_file: Option<SpecFile>,
    listeners: Vec<Bound>,
    admin: AdminSockets,
    admin_addr: SocketAddr,
    /// One object per row when written through the holder. See [`Self::workers`] for direct writes.
    workers: Arc<worker_objects::WorkerObjects>,
    kv_feed: KvFeed<Members>,
    prober: worker_objects::Prober,
    monitor: worker_objects::LoadMonitor,
    /// A configured provider runs only while this replica leads.
    #[cfg(feature = "discovery")]
    discovery: Option<Box<discovery::Discovery>>,
}

/// With Nagle's algorithm, delayed acknowledgements can stall a reply's small writes
/// for tens of milliseconds. gRPC uses `TcpIncoming::with_nodelay` for the same reason.
fn send_at_once(socket: &mut TcpStream) {
    if let Err(error) = socket.set_nodelay(true) {
        warn!(%error, "an accepted socket keeps the kernel's send delay");
    }
}

type AdminSockets = TapIo<TcpListener, fn(&mut TcpStream)>;

enum Leave {
    Signal,
    Task(Option<Result<Result<(), Error>, JoinError>>),
    Election,
}

struct Bound {
    name: String,
    scopes: Vec<Scope>,
    addr: SocketAddr,
    listener: TcpIncoming,
    server: Server,
    tls: Option<tls::Material>,
    /// How the listener's calls come by a principal.
    layer: Layer,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Addresses {
    /// The gRPC listeners, in configuration order.
    pub listeners: Vec<ListenerAddress>,
    pub admin: SocketAddr,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ListenerAddress {
    pub name: String,
    pub scopes: Vec<Scope>,
    pub addr: SocketAddr,
    pub tls: bool,
}

impl Addresses {
    /// Where `scope` is served.
    pub fn of(&self, scope: Scope) -> Option<SocketAddr> {
        self.listeners
            .iter()
            .find(|l| l.scopes.contains(&scope))
            .map(|l| l.addr)
    }
}

/// A controller that did not start or did not serve.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("configuration: {0}")]
    Config(#[from] ConfigError),
    /// A listener's address could not be bound.
    #[error("listener {name} on {addr}: {source}")]
    Bind {
        name: String,
        addr: SocketAddr,
        #[source]
        source: io::Error,
    },
    /// A listener's TLS files were refused.
    #[error("listener {name}: {source}")]
    Tls {
        name: String,
        #[source]
        source: TlsError,
    },
    /// A listener's TLS material did not parse.
    #[error("listener {name} tls: {source}")]
    TlsConfig {
        name: String,
        #[source]
        source: tonic::transport::Error,
    },
    /// A listener failed while serving.
    #[error("listener {name}: {source}")]
    Serve {
        name: String,
        #[source]
        source: tonic::transport::Error,
    },
    /// The admin listener could not be bound or failed while serving.
    #[error("admin listener: {0}")]
    Admin(#[source] io::Error),
    /// The spec file could not be read, or its document does not run.
    #[error("the spec file {}: {source}", .path.display())]
    SpecFile {
        path: PathBuf,
        #[source]
        source: SpecRejected,
    },
    /// See [`StoreRefused`] for directory, generation and source conflicts.
    #[error("the spec store {}: {source}", .path.display())]
    SpecStore {
        path: PathBuf,
        #[source]
        source: StoreRefused,
    },
    /// The lease could not be opened or the elector refused its identity.
    #[error("the election's lease: {0}")]
    Lease(#[source] LeaseError),
    #[error("the election thread: {0}")]
    ElectionThread(#[source] io::Error),
    #[error("the deciding threads: {0}")]
    DecisionThreads(#[source] io::Error),
    /// Without the election thread, this replica stops renewing the lease and shuts down.
    #[error("the election thread ended before the shutdown")]
    ElectionEnded,
    /// The affected models lose their decision slot, so the controller stops and gives up the lead.
    #[error("a deciding thread ended before the shutdown")]
    DecisionThreadEnded,
    #[error("a listener stopped before the shutdown")]
    Stopped,
    #[error("a listener task ended abnormally: {0}")]
    Task(String),
}

impl Controller {
    /// [`Controller::bind_with`] over the stock build's stages.
    pub async fn bind(config: Config) -> Result<Self, Error> {
        Self::bind_with(config, StageRegistry::builtin()).await
    }

    /// See [`Self::stage_registry`] and [`StageRegistry::stating_places_by_frames`] for client
    /// duties, canary rings and uncached estimates. A frame without ring places falls back to
    /// the stage's block ring, so prefix depths must fit the view's blocks. With request-based
    /// matches, validation rejects a second profile needing separate holder rows for the same
    /// model and side. Frames lack the placing calls' support for per-profile `single` rows.
    fn served_catalog(catalog: StageRegistry) -> StageRegistry {
        catalog
            .holding_requests()
            .stating_tenants()
            .holding_labels()
            .keying_by_binding()
            .naming_profiles()
            .following_first_decisions()
            .issuing_session_ids()
            .reading_no_share()
            .reading_no_holders_by_profile()
            .lending_no_rings()
            .answering_no_refusal_blocks()
            .counting_no_worker_load()
            .asking_no_controller()
            .stating_places_by_frames()
    }

    /// Validate configuration, install the process crypto provider, parse TLS, bind listeners,
    /// open the lease and build the store. Binding neither serves requests nor takes the lease.
    /// Built-in and custom stages follow [`crate::stages::Lifecycle`], including its session
    /// exceptions for singles and each pair side. The store reports membership. Lease events
    /// include canary leases. Gateways report dispatch, completion and release.
    /// A dispatch deadline, unsent answer or gateway loss can also end a lease.
    ///
    /// A `single` canary uses the frame's key or seed and, for tenant selection, its tenant.
    /// Pair, encode and repeated decode calls each match bindings by their own frame's facts.
    /// For `pd-pair` and `epd`, a repeated decode keeps the lease's first canary choice.
    /// On picks, side shadows count after filing the pair's leases, including for encode.
    /// A repeated decode can ask its side's shadow again and count it on issue.
    pub async fn bind_with(config: Config, catalog: StageRegistry) -> Result<Self, Error> {
        Self::bound(config, catalog, None).await
    }

    /// Like [`Controller::bind_with`], using `connector` for all gRPC engine connections.
    /// Health calls must work for probes and runtime identification at registration.
    /// Discovery also reads labels. The monitor reads reports and accepts pushed records.
    /// The cache feed reads KV events for indexed workers. Return unimplemented for unsupported
    /// labels, reports or streams so the replica can proceed without them. HTTP uses the replica's
    /// clients, calling only [`EngineConnector::http_load_source`] on the connector. The replica
    /// keeps registration bounds, probe schedules, load intervals and deadlines, rows and leases.
    /// Only the command line selects discovery. Use [`run_dialing`] with a custom connector.
    ///
    /// # Errors
    ///
    /// As [`Controller::bind_with`].
    pub async fn bind_dialing(
        config: Config,
        catalog: StageRegistry,
        connector: Arc<dyn EngineConnector>,
    ) -> Result<Self, Error> {
        Self::bound(config, catalog, Some(connector)).await
    }

    async fn bound(
        config: Config,
        catalog: StageRegistry,
        connector: Option<Arc<dyn EngineConnector>>,
    ) -> Result<Self, Error> {
        config.validate()?;
        tls::install_crypto_provider();
        info!(
            controller_id = %config.controller_id,
            filters = ?catalog.filters().collect::<Vec<_>>(),
            scorers = ?catalog.scorers().collect::<Vec<_>>(),
            pickers = ?catalog.pickers().collect::<Vec<_>>(),
            "stages held"
        );
        let catalog = Arc::new(Self::served_catalog(catalog));
        let mut listeners = Vec::with_capacity(config.listeners.len());
        for listener in &config.listeners {
            let name = listener.name.clone();
            let mut server = Server::builder()
                .http2_keepalive_interval(Some(KEEPALIVE))
                .http2_keepalive_timeout(Some(ANSWER_WAIT));
            let tls = if let Some(tls) = &listener.tls {
                let material = tls::Material::read(tls)
                    .await
                    .map_err(|source| Error::Tls {
                        name: name.clone(),
                        source,
                    })?;
                server = server
                    .tls_config(material.server_config())
                    .map_err(|source| Error::TlsConfig {
                        name: name.clone(),
                        source,
                    })?;
                Some(material)
            } else {
                None
            };
            let mode = match &tls {
                Some(material) if material.mutual() => "mutual",
                Some(_) => "server",
                None => "off",
            };
            let bind = |source| Error::Bind {
                name: name.clone(),
                addr: listener.addr,
                source,
            };
            let socket = TcpListener::bind(listener.addr).await.map_err(bind)?;
            let addr = socket.local_addr().map_err(bind)?;
            info!(
                controller_id = %config.controller_id,
                listener = %name,
                %addr,
                scopes = ?listener.scopes,
                tls = mode,
                "listener bound"
            );
            listeners.push(Bound {
                name,
                scopes: listener.scopes.clone(),
                addr,
                listener: TcpIncoming::from(socket).with_nodelay(Some(true)),
                server,
                tls,
                layer: Layer::Off,
            });
        }
        let admin = TcpListener::bind(config.admin)
            .await
            .map_err(Error::Admin)?;
        let admin_addr = admin.local_addr().map_err(Error::Admin)?;
        let admin = admin.tap_io(send_at_once as fn(&mut TcpStream));
        info!(controller_id = %config.controller_id, addr = %admin_addr, "admin listener bound");
        // Clients dial the leader directly using the gateway address in its identity, if present.
        let gateway = listeners
            .iter()
            .find(|bound| bound.scopes.contains(&Scope::Gateway))
            .map(|bound| bound.addr)
            .ok_or(ConfigError::ScopeUnmounted(Scope::Gateway))?;
        let address = config.election.address(gateway)?;
        let identity = replication::election::identity(&config.controller_id, address.as_deref());
        let mut elector = replication::election::elector(&config.election, identity.clone())
            .await
            .map_err(Error::Lease)?;
        let settings = elector.settings();
        info!(
            controller_id = %config.controller_id,
            identity = %identity,
            lease = %config.election.lease,
            duration = ?settings.duration,
            renew_period = ?settings.renew_period,
            renew_deadline = ?settings.renew_deadline,
            "election"
        );
        let (standing, stood) = watch::channel(ElectionObservation::default());
        let steps = stood.clone();
        let journal = replication::journaled(&config.election.lease, config.decide_shards);
        // Use this replica's key and client identity even for rows discovered by another replica.
        #[cfg(feature = "discovery")]
        let found = config
            .discovery
            .as_ref()
            .map(DiscoverySettings::found_dial)
            .unwrap_or_default();
        #[cfg(not(feature = "discovery"))]
        let found = worker_objects::FoundDial::default();
        let (rows, overload) = (Arc::clone(&journal.0), config.worker_overload);
        let workers = Arc::new(match connector {
            Some(dials) => {
                worker_objects::WorkerObjects::with_connector(rows, dials, overload, found)
            }
            None => worker_objects::WorkerObjects::stating(rows, overload, found),
        });
        let kv_feed = KvFeed::new(workers.holder());
        // Lend the feed's indexes before the first decision. The engine keeps them across specs.
        journal.0.lend_cache_indexes(workers.cache_indexes());
        let (stop, stopped) = watch::channel(false);
        let (role, led) = watch::channel(None);
        let lead = worker_objects::ElectedLead::new(elector.fence(), led.clone());
        let monitor =
            worker_objects::LoadMonitor::new(&workers, config.load_poll_interval, Arc::new(lead));
        // Install both hooks before the first stream. Even standbys open load-only streams
        // for unindexed gRPC workers they dial, so promotion can use an open stream.
        monitor.fed_by(&kv_feed);
        let (lag_writer, lag) = Lag::new(replication::standby::synced_within(
            config.load_poll_interval,
        ));
        replication::standby::elect_synced_first(&mut elector, &lag);
        // The last contact with a leader helps schedule probes at term start (see `Prober::start`).
        let prober =
            worker_objects::Prober::new(Arc::clone(&workers), elector.fence(), Arc::clone(&lag));
        // Take both handles here. No `Shared` method returns the store or its log.
        let (store, log) = (Arc::clone(&journal.0), Arc::clone(&journal.1));
        // Under a shared lease, install the fence even without a spec source. Source writes
        // and the spec hook's worker status updates require this replica to lead.
        let shared = Shared::new(
            config.controller_id.clone(),
            address.unwrap_or_default(),
            &elector,
            (stood, stopped, led, Arc::clone(&lag)),
            (
                journal.0,
                journal.1,
                journal.2,
                workers.holder(),
                monitor.loads(),
            ),
            (Arc::clone(&catalog), &config.election.lease),
            config.decide_shards,
        )
        .map_err(Error::DecisionThreads)?
        .configured(config.load_poll_interval, config.replica_flags());
        let (phase, readiness) = readiness::channel(elector.fence(), steps, lag, log);
        let shared = Arc::new(shared);
        #[cfg(feature = "discovery")]
        let discovery = config
            .discovery
            .as_ref()
            .map(|settings| {
                // Like control calls, discovery must check the store's leading term on each write.
                let door = shared.replica_writer();
                discovery::Discovery::registering(
                    settings,
                    &workers.holder(),
                    Arc::new(door),
                    elector.fence(),
                    config.worker_overload,
                    (&store, shared.generations.entries()),
                )
                .map(Box::new)
            })
            .transpose()?;
        // On entry into service, the queue asks the worker's source to register it again.
        #[cfg(feature = "discovery")]
        let prober = match discovery.as_ref().and_then(|discovery| discovery.queue()) {
            Some(queue) => prober.asking(queue),
            None => prober,
        };
        Ok(Self {
            config,
            catalog,
            phase,
            readiness,
            metrics: Arc::new(shared.metrics()),
            fence: elector.fence(),
            elector,
            standing,
            stop,
            role,
            store,
            shared,
            lag: lag_writer,
            spec_file: None,
            listeners,
            admin,
            admin_addr,
            workers,
            kv_feed,
            prober,
            monitor,
            #[cfg(feature = "discovery")]
            discovery,
        })
    }

    /// Where the controller listens; every port is the bound one.
    pub fn addresses(&self) -> Addresses {
        Addresses {
            listeners: self
                .listeners
                .iter()
                .map(|bound| ListenerAddress {
                    name: bound.name.clone(),
                    scopes: bound.scopes.clone(),
                    addr: bound.addr,
                    tls: bound.tls.is_some(),
                })
                .collect(),
            admin: self.admin_addr,
        }
    }

    /// Check only after configuring the listener layers.
    fn follows(&self) -> Result<(u16, Option<ClientTlsConfig>), NoFollow> {
        if !self.config.election.lease.is_shared() {
            return Err(NoFollow::Lease);
        }
        following(&self.listeners, &self.config.controller_id)
    }

    fn tell_follows(&self) -> Option<(u16, Option<ClientTlsConfig>)> {
        let follows = match self.follows() {
            Ok(dial) => Some(dial),
            Err(NoFollow::Lease) => None,
            Err(why) => {
                warn!(
                    controller_id = %self.config.controller_id,
                    why = why.as_str(),
                    "this replica follows no leader: after a takeover it starts with no worker list and no spec generations from the old leader"
                );
                self.metrics.replication_off(true);
                return None;
            }
        };
        self.metrics.replication_off(false);
        follows
    }

    /// Standbys dial the leader on their own replication port, so replicas must agree
    /// on that port. A replica that cannot follow may still configure port `0`.
    fn names_its_port(&self) -> Result<(), ConfigError> {
        match unnamed_port(&self.config.listeners) {
            Some(name) if self.follows().is_ok() => {
                Err(ConfigError::ReplicationPortUnnamed(name.to_owned()))
            }
            _ => Ok(()),
        }
    }

    /// Trust the caller's `x-smg-principal` metadata on every call (`METHOD_AS_TOLD`).
    /// Anyone who can reach this listener can act as any principal in its scopes.
    /// Use only within one trust domain, such as loopback or behind a verifying mesh.
    /// This is off by default. Call between [`Controller::bind`] and [`Controller::serve`].
    /// Replicas can use mutual TLS instead.
    ///
    /// # Errors
    ///
    /// No listener has the name, or the listener verifies its callers
    /// against a client CA: a listener has one credential rule.
    pub fn identity_as_told(&mut self, listener: &str) -> Result<(), ConfigError> {
        let bound = self
            .listeners
            .iter_mut()
            .find(|bound| bound.name == listener)
            .ok_or_else(|| ConfigError::UnknownListener(listener.to_owned()))?;
        // Use the TLS material read at bind time, without rereading the configuration.
        if bound.tls.as_ref().is_some_and(tls::Material::mutual) {
            return Err(ConfigError::AsToldBesideClientCa(listener.to_owned()));
        }
        bound.layer = Layer::AsTold;
        warn!(
            controller_id = %self.config.controller_id,
            listener = %bound.name,
            addr = %bound.addr,
            scopes = ?bound.scopes,
            "identities are taken as told on this listener: nothing is verified, and whoever reaches it acts as any principal of its scopes"
        );
        Ok(())
    }

    /// Binding fixes the stage registry, including [`StageRegistry::holding_labels`].
    /// A name the engine refuses can appear here but no spec may use it. A host validates
    /// pushes against its own registry. Unsupported `override: allowed` or `issue_session_id`
    /// settings fail at their fields. Without [`StageRegistry::keying_by_binding`], conflicting
    /// session key sources for bindings that can take the same request fail at the later rule.
    /// A rejected push leaves the running spec intact.
    ///
    /// The controller trusts the client's tenant. Omitting it prevents tenant matches. Send
    /// the uncut priority for the controller to limit. Use the matching binding's key sources
    /// and send issued IDs as keys ([`StageRegistry::issuing_session_ids`]). The controller
    /// derives no key and pins nothing without one. On any frame, including decode, an absent
    /// `DecideRequest.named_profile` (as on older clients) leaves the binding's profile in effect.
    pub fn stage_registry(&self) -> &StageRegistry {
        &self.catalog
    }

    /// Validate the file against [`Self::stage_registry`] before serving. This call rejects
    /// unreadable or invalid files and second sources. See `docs/guarantees.md`, “From a file”.
    /// With a private lease, apply immediately. [`Self::serve`] watches for changes. Generation
    /// numbers default to 1, then the next number, unless the file sets `generation`.
    /// Rejection leaves the running generation intact.
    ///
    /// A shared lease defers application regardless of listener order. Until a spec runs,
    /// `GetPolicySpec` reports none and a leader cannot decide requests. Followers use the
    /// leader's logged generations and numbers. They show readable files to the spec manager
    /// without applying them. At first takeover or when that lead opens, apply the startup spec
    /// only if no generation runs. On promotion, reread unless the contents have run here
    /// since the file acquired them. This keeps a lagging mount from reverting an update.
    pub async fn spec_file(&mut self, path: impl Into<PathBuf>) -> Result<(), Error> {
        let path = path.into();
        let generations = Arc::clone(&self.shared.generations);
        // Under a shared lease a watch may publish only in the term that read the bytes.
        let read = {
            let (path, generations) = (path.clone(), Arc::clone(&generations));
            tokio::task::spawn_blocking(move || SpecFile::start(path, generations))
        };
        match read.await {
            Ok(Ok(file)) => self.spec_file = Some(file),
            Ok(Err(source)) => return Err(Error::SpecFile { path, source }),
            Err(join) => return Err(Error::Task(join.to_string())),
        }
        info!(
            controller_id = %self.config.controller_id,
            path = %path.display(),
            generation = generations.generation(),
            at_first_take = generations.starts_deferred(),
            "spec file"
        );
        self.metrics.spec(generations);
        Ok(())
    }

    /// Use `dir` for persistent specs (see `docs/guarantees.md`, “From a spec store”).
    /// Wait up to [`Config::shutdown_grace`] for the exclusive file lock. Read only after
    /// acquiring it to include the previous holder's last apply. Run the newest usable
    /// generation under its filename's number and count each newer rejection. An empty
    /// store starts without a spec until the first apply.
    ///
    /// While leading, enforce-mode `ApplyPolicySpec` persists before applying the next
    /// generation. Rollback reuses a stored spec as the next generation. Reads can request
    /// a generation by number. A standby cannot inherit a replica's directory on promotion,
    /// so shared leases are refused. See [`StoreRefused`] for startup refusals, including
    /// duplicate generation numbers, a directory moved during the wait or a second source.
    pub async fn spec_store(&mut self, dir: impl Into<PathBuf>) -> Result<(), Error> {
        let path = dir.into();
        let refused = |source| Error::SpecStore {
            path: path.clone(),
            source,
        };
        if self.config.election.lease.is_shared() {
            return Err(refused(StoreRefused::BesideASharedLease));
        }
        // Avoid waiting on our own directory lock. The spec manager rechecks under its lock.
        if self.shared.generations.bound() {
            return Err(refused(StoreRefused::SecondSource));
        }
        let generations = Arc::clone(&self.shared.generations);
        let metrics = Arc::clone(&self.metrics);
        let controller_id = self.config.controller_id.clone();
        let bound = {
            let path = path.clone();
            // Use this start's grace period to allow a stopping controller to release its lock.
            let wait = self.config.shutdown_grace;
            // Keep the log and metrics with the bind in case the caller stops waiting.
            tokio::task::spawn_blocking(move || {
                let store = SpecStore::open_within(path, wait)?;
                // Use the same resolved path as the lock wait.
                let held = store.dir().to_owned();
                generations.bind_store(store)?;
                info!(
                    controller_id = %controller_id,
                    path = %held.display(),
                    generation = generations.generation(),
                    "spec store"
                );
                metrics.spec(generations);
                Ok(())
            })
        };
        match bound.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(source)) => Err(refused(source)),
            Err(join) => Err(Error::Task(join.to_string())),
        }
    }

    /// The store the serve's tasks and the scopes' calls feed and read.
    pub fn store(&self) -> Arc<MemoryStore> {
        Arc::clone(&self.store)
    }

    /// Read-only access to the replica's cache-event tables, including row cursors,
    /// indexed blocks, resync counts and model block sizes.
    pub fn kv_tables(&self) -> Arc<KvTables> {
        self.workers.kv_tables()
    }

    /// To register from the controller process, call [`Objects::upsert`] only while leading
    /// ([`Self::readiness`]). Host writes through the holder do not check the term. See
    /// [`Objects`], “A host's write calls”, for the consequences on a follower.
    ///
    /// Rows written directly through [`Self::store`] lack a worker object and stay out of
    /// the first copy until a full cut is installed. A standby also installs such a row
    /// on the next event carrying it that the store accepts.
    pub fn workers(&self) -> Arc<Objects<Members>> {
        self.workers.holder()
    }

    /// A read handle on the controller's state, valid across [`Self::serve`].
    pub fn readiness(&self) -> Readiness {
        self.readiness.clone()
    }

    /// Readiness, `Leader` and the shard threads share this fence across [`Self::serve`].
    /// Threads check it before sending each decision. Past the renew deadline it shows no lead.
    pub fn fence(&self) -> Arc<Fence> {
        Arc::clone(&self.fence)
    }

    /// Deciding threads hold this channel from bind through [`Self::serve`]. The monitor starts on
    /// promotion and publishes snapshots from polls and pushed records. On observing follower
    /// status it drops pushes and stops polling. Stop publishes an empty snapshot, though a
    /// group loop retired just before stop may still publish a report.
    pub fn loads(&self) -> LoadReceiver {
        self.monitor.loads()
    }

    /// A replica that can follow must configure a nonzero replication port before serving
    /// ([`ConfigError::ReplicationPortUnnamed`]). Listeners accept immediately. After the first
    /// lease observation overall health (`""`) tracks readiness. A nonleader running a standby
    /// is [`State::Syncing`] until synced and ready only while synced. See [`SERVICE_NAME`].
    /// Loss of the watched term ends even idle worker watches with `ABORTED`. A standby watch
    /// without a term rechecks sync on lag changes and expiry, ending if it loses sync.
    ///
    /// On `shutdown`, enter [`State::Draining`], report `NOT_SERVING` overall and signal the
    /// election thread to close the fence before attempting release. Listeners keep accepting
    /// through the settle window. Open `Decide` streams then end with `UNAVAILABLE`. The rest of
    /// the grace period bounds the drain. Early exit of a listener, the election thread or a
    /// deciding thread ends the serve with an error and closes the other listeners.
    pub async fn serve(self, shutdown: impl Future<Output = ()>) -> Result<(), Error> {
        self.serve_until(shutdown, std::future::pending()).await
    }

    /// Tests resolve `fault` to simulate a listener failure.
    async fn serve_until(
        self,
        shutdown: impl Future<Output = ()>,
        fault: impl Future<Output = Error>,
    ) -> Result<(), Error> {
        self.names_its_port()?;
        let dial = self.tell_follows();
        let follows = dial.is_some();
        let Self {
            config,
            phase,
            readiness,
            metrics,
            elector,
            standing,
            stop,
            role,
            store,
            shared,
            workers,
            lag,
            spec_file,
            listeners,
            admin,
            kv_feed,
            prober,
            monitor,
            #[cfg(feature = "discovery")]
            discovery,
            ..
        } = self;
        let mut tasks: JoinSet<Result<(), Error>> = JoinSet::new();
        let mut reporters = Vec::with_capacity(listeners.len());
        let mut doors = Vec::new();
        for bound in listeners {
            let (reporter, health) = tonic_health::server::health_reporter();
            reporter
                .set_service_status("", ServingStatus::NotServing)
                .await;
            reporter
                .set_service_status(SERVICE_NAME, ServingStatus::NotServing)
                .await;
            if bound.scopes.contains(&Scope::Control) && bound.layer != Layer::Off {
                doors.push(reporter.clone());
            }
            let routes = Service::new(bound.scopes, Arc::clone(&shared)).routes(bound.layer);
            let mut stop = stop.subscribe();
            let name = bound.name;
            let incoming = bound.listener;
            let mut server = bound.server;
            tasks.spawn(async move {
                server
                    .add_routes(routes)
                    .add_service(health)
                    .serve_with_incoming_shutdown(incoming, async move {
                        let _ = stop.wait_for(|stop| *stop).await;
                    })
                    .await
                    .map_err(|source| Error::Serve { name, source })
            });
            reporters.push(reporter);
        }
        let teller = tell_role(readiness.clone(), stop.subscribe(), doors, role);
        tasks.spawn(async move {
            teller.await;
            Ok(())
        });
        // Capture both readers before spawning their tasks. Sample counts at render time.
        let loads = {
            let (loads, probes) = (monitor.counts(), prober.counts());
            Arc::new(move || {
                let mut totals = loads();
                totals.probes = probes();
                totals
            })
        };
        metrics.worker_loads(
            Arc::clone(workers.holder().registry()),
            shared.loads.clone(),
        );
        metrics.worker_kv(workers.holder());
        if let Some((port, tls)) = dial {
            info!(
                controller_id = %config.controller_id,
                port,
                "this replica follows its leader while it does not lead"
            );
            let standby = Standby::new(Arc::clone(&shared), port, tls, lag);
            // Compare at sync start. The frame and matching lease can arrive in either order.
            let compares = Arc::clone(&shared.generations).compares_at_syncs(stop.subscribe());
            tasks.spawn(async move {
                compares.await;
                Ok(())
            });
            let standby_stop = stop.subscribe();
            tasks.spawn(async move {
                standby.run(standby_stop).await;
                Ok(())
            });
        }
        {
            let kv_stop = stop.subscribe();
            tasks.spawn(async move {
                kv_feed.run(kv_stop).await;
                Ok(())
            });
            // Only leaders probe worker health. Even a lone replica waits for election.
            let (probes_stop, led) = (stop.subscribe(), shared.role.clone());
            tasks.spawn(async move {
                prober.run(probes_stop, led).await;
                Ok(())
            });
            // See `LoadMonitor::run` for stop ordering and direct transitions between terms.
            let (loads_stop, led) = (stop.subscribe(), shared.role.clone());
            tasks.spawn(async move {
                monitor.run(loads_stop, led).await;
                Ok(())
            });
        }
        #[cfg(feature = "discovery")]
        if let Some(discovery) = discovery {
            let standing = shared.steps();
            let discovery_stop = stop.subscribe();
            tasks.spawn(async move {
                discovery.run(standing, discovery_stop).await;
                Ok(())
            });
        }
        // The reconnect grace period, departed workers, dispatch deadlines and current
        // engine's upkeep share the sweep clock (see `Gateways::run`).
        let sweep = shared.presence_task(stop.subscribe());
        tasks.spawn(async move {
            sweep.await;
            Ok(())
        });
        // The store's engine has no task of its own to update admission load limits.
        let (published, told_stop) = (shared.loads.clone(), stop.subscribe());
        let rows = workers.holder();
        let told = frame_loads::tell_engine(Arc::clone(&store), rows, published, told_stop);
        tasks.spawn(async move {
            told.await;
            Ok(())
        });
        // Release a snapshot cut if its stream takes no part for the full timeout.
        let restores = shared.replication.clone();
        let restores_stop = stop.subscribe();
        tasks.spawn(async move {
            restores.run(restores_stop).await;
            Ok(())
        });
        if let Some(file) = spec_file {
            let (file_stop, led) = (stop.subscribe(), shared.role.clone());
            tasks.spawn(async move {
                file.run_with_role(file_stop, led)
                    .await
                    .map_err(|join| Error::Task(join.to_string()))
            });
        }
        // Nothing restarts a deciding thread after it unwinds. See `Error::DecisionThreadEnded`.
        let mut unwound = shared.deciders.ended();
        let mut deciders_stop = stop.subscribe();
        tasks.spawn(async move {
            let told = async { unwound.wait_for(|unwound| *unwound).await.is_ok() };
            let stopped = async {
                let _ = deciders_stop.wait_for(|stop| *stop).await;
            };
            tokio::select! {
                true = told => Err(Error::DecisionThreadEnded),
                () = stopped => Ok(()),
            }
        });
        let app = admin::router(admin::Admin {
            readiness: readiness.clone(),
            metrics: Arc::clone(&metrics),
            loads,
            decides: Arc::clone(shared.deciders.counts()),
            store: Arc::clone(&store),
            outside: {
                // Use the generation current at each render.
                let (rows, store) = (workers.holder(), Arc::clone(&store));
                Arc::new(move || store.deciding(|world| rows.outside(world.spec().lists())))
            },
        });
        let mut admin_stop = stop.subscribe();
        tasks.spawn(async move {
            axum::serve(admin, app)
                .with_graceful_shutdown(async move {
                    let _ = admin_stop.wait_for(|stop| *stop).await;
                })
                .await
                .map_err(Error::Admin)
        });
        let mut looks = shared.steps();
        let mut election = shared
            .elect(elector, standing)
            .map_err(Error::ElectionThread)?;
        metrics.election(election.failed_steps());

        let mut shutdown = pin!(shutdown);
        let mut fault = pin!(fault);
        // Keep the rollout blocked until the first successful lease observation.
        let first_look = async { looks.wait_for(|standing| standing.looked).await.is_ok() };
        let starting = tokio::select! {
            looked = first_look => if looked { None } else { Some(Leave::Election) },
            () = &mut shutdown => Some(Leave::Signal),
            joined = tasks.join_next() => Some(Leave::Task(joined)),
            error = &mut fault => Some(Leave::Task(Some(Ok(Err(error))))),
        };
        let leave = match starting {
            Some(leave) => leave,
            None => {
                // Without a standby, publish `SERVING` before changing phase.
                let mut told = None;
                if !follows {
                    for reporter in &reporters {
                        reporter
                            .set_service_status("", ServingStatus::Serving)
                            .await;
                    }
                    told = Some(true);
                }
                phase.send_replace(Phase::Serving);
                let mut word = Box::pin(tell_readiness(
                    readiness.clone(),
                    &reporters,
                    told,
                    follows,
                    &config.controller_id,
                    &store,
                ));
                tokio::select! {
                    () = &mut shutdown => Leave::Signal,
                    joined = tasks.join_next() => Leave::Task(joined),
                    () = election.ended() => Leave::Election,
                    error = &mut fault => Leave::Task(Some(Ok(Err(error)))),
                    never = &mut word => match never {},
                }
            }
        };

        phase.send_replace(Phase::Draining);
        for reporter in &reporters {
            reporter
                .set_service_status("", ServingStatus::NotServing)
                .await;
        }
        // Start release before settling, while listeners can still answer `Leader`.
        election.stop();
        let error = match leave {
            Leave::Signal => None,
            Leave::Task(Some(Ok(Ok(()))) | None) => Some(Error::Stopped),
            Leave::Task(Some(Ok(Err(error)))) => Some(error),
            Leave::Task(Some(Err(join))) => Some(Error::Task(join.to_string())),
            Leave::Election => Some(Error::ElectionEnded),
        };
        // Clock overflow leaves the election thread wait unbounded.
        let deadline = tokio::time::Instant::now().checked_add(config.shutdown_grace);
        let result = if let Some(error) = error {
            error!(controller_id = %config.controller_id, %error, "the serve ended before the shutdown");
            tasks.abort_all();
            while tasks.join_next().await.is_some() {}
            Err(error)
        } else {
            info!(
                controller_id = %config.controller_id,
                settle = ?config.shutdown_settle,
                grace = ?config.shutdown_grace,
                "draining"
            );
            tokio::time::sleep(config.shutdown_settle).await;
            stop.send_replace(true);
            let rest = config.shutdown_grace.saturating_sub(config.shutdown_settle);
            let drained = timeout(rest, async {
                while let Some(joined) = tasks.join_next().await {
                    match joined {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => return Err(error),
                        Err(join) => return Err(Error::Task(join.to_string())),
                    }
                }
                Ok(())
            })
            .await;
            match drained {
                Ok(result) => result,
                Err(_elapsed) => {
                    warn!(
                        controller_id = %config.controller_id,
                        open = tasks.len(),
                        "the grace period ran out; closing the listeners"
                    );
                    tasks.abort_all();
                    while tasks.join_next().await.is_some() {}
                    Ok(())
                }
            }
        };
        // On either exit, wait for release up to the deadline. The election thread
        // spaces release attempts at least one renew period apart, measured from their starts.
        match deadline {
            Some(deadline) => {
                if tokio::time::timeout_at(deadline, election.ended())
                    .await
                    .is_err()
                {
                    warn!(
                        controller_id = %config.controller_id,
                        "the election thread outlived the grace period; a lease it holds expires by its duration"
                    );
                }
            }
            None => election.ended().await,
        }
        if result.is_ok() {
            info!(controller_id = %config.controller_id, "stopped");
        }
        result
    }
}

/// Sole writer of the role and named health. Use [`Readiness::led`] even during startup,
/// when the fence may admit watches. Publish each new term even if leadership looks
/// unchanged, since release and takeover can fall between reads. [`Readiness::moved_by`]
/// wakes us for fence transitions between election steps. Dropping the sender on exit,
/// even on error, wakes and ends waiting watches.
async fn tell_role(
    mut role: Readiness,
    mut stop: watch::Receiver<bool>,
    doors: Vec<HealthReporter>,
    told: watch::Sender<Option<u64>>,
) {
    let (mut last, mut left) = (None, false);
    loop {
        let (led, turn) = role.led();
        let led = led.filter(|_| !left);
        let leads = led.is_some();
        // Never await between the fence read and notifying watches. Repeat `None` on every
        // turn without a lead, even on drain, to end watches admitted before the term was told.
        if leads {
            told.send_if_modified(|was| std::mem::replace(was, led) != led);
        } else {
            told.send_replace(None);
        }
        if last != Some(leads) {
            let word = if leads {
                ServingStatus::Serving
            } else {
                ServingStatus::NotServing
            };
            for door in &doors {
                door.set_service_status(SERVICE_NAME, word).await;
            }
            last = Some(leads);
        }
        if left {
            return;
        }
        // On stop or loss of the controller, publish one final `None` before returning.
        tokio::select! {
            _ = stop.wait_for(|stop| *stop) => left = true,
            moved = role.moved_by(turn) => left = moved.is_none(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NoFollow {
    Lease,
    Listener,
    /// A replication listener that assigns no principal would refuse every standby.
    Principal,
    ClientCa,
    CertificateName,
}

impl NoFollow {
    fn as_str(self) -> &'static str {
        match self {
            Self::Lease => "the lease is this replica's own",
            Self::Listener => "no listener serves the replication scope",
            Self::Principal => "the replication listener places no principal",
            Self::ClientCa => {
                "the TLS replication listener has no client CA (--replication-client-ca)"
            }
            Self::CertificateName => {
                "the replication certificate lacks an exact subject alternative name for this controller ID"
            }
        }
    }
}

fn unnamed_port(listeners: &[Listener]) -> Option<&str> {
    listeners
        .iter()
        .find(|listener| listener.scopes.contains(&Scope::Replication) && listener.addr.port() == 0)
        .map(|listener| listener.name.as_str())
}

fn following(
    listeners: &[Bound],
    controller_id: &str,
) -> Result<(u16, Option<ClientTlsConfig>), NoFollow> {
    let mut why = NoFollow::Listener;
    for listener in listeners
        .iter()
        .filter(|bound| bound.scopes.contains(&Scope::Replication))
    {
        let port = listener.addr.port();
        if let Some(material) = &listener.tls {
            if let Some(tls) = material.client_config(controller_id) {
                return Ok((port, Some(tls)));
            }
            why = if material.mutual() {
                NoFollow::CertificateName
            } else {
                NoFollow::ClientCa
            };
        } else if listener.layer == Layer::AsTold {
            return Ok((port, None));
        } else {
            why = NoFollow::Principal;
        }
    }
    Err(why)
}

/// Sole writer of overall health while serving. Pass the initial status in `told`.
/// Without a standby, readiness holds from the first lease observation until drain.
async fn tell_readiness(
    mut role: Readiness,
    reporters: &[HealthReporter],
    mut told: Option<bool>,
    follows: bool,
    controller_id: &str,
    store: &MemoryStore,
) -> Infallible {
    let mut said = None;
    loop {
        let (state, turn) = role.read();
        let ready = state.is_ready();
        if told != Some(ready) {
            let word = if ready {
                ServingStatus::Serving
            } else {
                ServingStatus::NotServing
            };
            for reporter in reporters {
                reporter.set_service_status("", word).await;
            }
            told = Some(ready);
        }
        if said != Some(ready) {
            if ready {
                info!(
                    controller_id,
                    role = state.as_str(),
                    membership_epoch = store.epoch(),
                    "ready"
                );
            } else {
                info!(
                    controller_id,
                    role = state.as_str(),
                    "not ready: the standby is not synced with its leader"
                );
            }
            said = Some(ready);
        }
        if !follows || role.moved_by(turn).await.is_none() {
            std::future::pending::<()>().await;
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/tests.rs"]
mod tests;
