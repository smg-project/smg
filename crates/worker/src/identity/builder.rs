use std::{collections::HashMap, marker::PhantomData, sync::Arc, time::Duration};

use arc_swap::{ArcSwap, ArcSwapOption};
use tokio::sync::mpsc;

#[cfg(feature = "workflow")]
use super::basic::ExplicitCardFields;
use super::{
    basic::{
        BasicWorker, CardIndex, ConnectionMode, RuntimeType, WorkerMetadata, WorkerRuntime,
        WorkerType, ZmqRankDiscovery,
    },
    endpoint::Endpoint,
    metadata::{
        resolved_bootstrap_port, DecodingLabels, NixlPushEndpoint, SpecCardIndex, WorkerKeyCheck,
    },
    running_window::running_window,
};
use crate::{
    connection::{
        backend_tls::PoolTlsPolicyGuard,
        engine::{
            ConnectorDefault, EngineConnection, EngineConnectionCache, EngineConnector, NoConnector,
        },
        http_client::LazyHttpClient,
    },
    health::{
        circuit_breaker::{CircuitBreaker, CircuitBreakerConfig},
        overload::OverloadThresholds,
        resilience::{ResolvedResilience, StatusTables},
    },
    identity::basic::Worker,
    labels::{MediaRefSchemes, PeerPrefix, DECLARED_PROVIDER_LABEL},
    metrics::writers::WorkerHandles,
    model_card::ModelCard,
    pd::{pairing::PdPairing, prepared_input::PreparedInputCapability},
    registry::event::WorkerSignal,
    settings::DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
    worker::{
        ConstrainedDecoding, HealthCheckConfig, OverloadUpdate, WorkerModels, WorkerSpec,
        WorkerStatus,
    },
};

/// The URL of the rank `rank` of the engine at `base`.
pub fn rank_url(base: &str, rank: usize) -> String {
    format!("{base}@{rank}")
}

/// `D` names the connector of a worker the builder is handed none for; a host names the builder
/// with its own ([`ConnectorDefault`]).
pub struct BasicWorkerBuilder<D = NoConnector> {
    spec: WorkerSpec,
    kv_report_error: Option<&'static str>,
    provider_managed_kv: bool,
    key_check: WorkerKeyCheck,
    health_config: Option<HealthCheckConfig>,
    health_endpoint: String,
    zmq_startup_timeout: Option<Duration>,
    /// Bounds a request over the ZMQ link from dispatch to last message; the link's streams are
    /// unbounded when not set.
    zmq_request_timeout: Option<Duration>,
    circuit_breaker_config: CircuitBreakerConfig,
    engine_connection: Option<Arc<dyn EngineConnection>>,
    zmq_rank_discovery: ZmqRankDiscovery,
    shared_engine_connection: Option<Arc<EngineConnectionCache>>,
    engine_connector: Option<Arc<dyn EngineConnector>>,
    default_connector: PhantomData<fn() -> D>,
    http_client: Option<Arc<LazyHttpClient>>,
    http_client_policy_guard: Option<PoolTlsPolicyGuard>,
    http_request_base_url: Option<String>,
    http2: bool,
    resilience: Option<ResolvedResilience>,
    /// Unset, health-checked workers start `Pending` and `disable_health_check` workers start
    /// `Ready`; a caller replacing a worker passes the old status to avoid kicking it back to
    /// Pending.
    initial_status: Option<WorkerStatus>,
    connect_signal_tx: Option<mpsc::UnboundedSender<WorkerSignal>>,
    overload_defaults: OverloadThresholds,
    discovered_labels: HashMap<String, String>,
    discovered_models: bool,
    declared_provider: Option<String>,
    /// Card fields set by hand at registration; carried by `carrying`, cleared by `from_spec` and
    /// by `models`/`model` when the model id or shape changes. Set after `.model(...)`/`.models(...)`.
    #[cfg(feature = "workflow")]
    pub(crate) explicit_card_fields: ExplicitCardFields,
}

impl<D: ConnectorDefault> BasicWorkerBuilder<D> {
    /// Create a new builder with only the URL (uses default WorkerSpec)
    pub fn new(url: impl Into<String>) -> Self {
        Self::from_spec(WorkerSpec::new(url))
    }

    /// Create a builder from an existing WorkerSpec, every other setting at its default.
    pub fn from_spec(spec: WorkerSpec) -> Self {
        Self {
            spec,
            kv_report_error: None,
            provider_managed_kv: false,
            key_check: WorkerKeyCheck::default(),
            health_config: None,
            health_endpoint: "/health".to_string(),
            zmq_startup_timeout: None,
            zmq_request_timeout: None,
            circuit_breaker_config: CircuitBreakerConfig::default(),
            engine_connection: None,
            zmq_rank_discovery: ZmqRankDiscovery::Disabled,
            shared_engine_connection: None,
            engine_connector: None,
            default_connector: PhantomData,
            http_client: None,
            http_client_policy_guard: None,
            http_request_base_url: None,
            http2: false,
            resilience: None,
            initial_status: None,
            connect_signal_tx: None,
            overload_defaults: OverloadThresholds::default(),
            discovered_labels: HashMap::new(),
            discovered_models: false,
            declared_provider: None,
            #[cfg(feature = "workflow")]
            explicit_card_fields: ExplicitCardFields::empty(),
        }
    }

    /// Check whether `key` may be the API key of a rebuild of `worker`, against its URLs and the
    /// discovery address it was found at; the error says why the key is refused.
    pub fn check_replacement_key(worker: &dyn Worker, key: &str) -> Result<(), &'static str> {
        let default = WorkerKeyCheck::default();
        let previous = worker.as_any().downcast_ref::<BasicWorker>();
        let policy = previous.map_or(&default, |worker| &worker.key_check);
        let supports_tls = worker
            .engine_connector()
            .or_else(D::default_connector)
            .is_some_and(|connector| connector.supports_tls());
        policy.check_with_tls(
            &worker.metadata().spec,
            *worker.connection_mode(),
            key,
            supports_tls,
        )
    }

    /// A builder holding a live worker's spec, resolved settings, HTTP client and current status,
    /// so a rebuild keeps what registration resolved.
    pub fn carrying(worker: &Arc<dyn Worker>) -> Self {
        let metadata = worker.metadata();
        let mut builder = Self::from_spec((*metadata.spec).clone())
            .http2(worker.http2())
            .discovered_labels((*metadata.discovered_labels).clone())
            .health_config(metadata.health_config.clone())
            .health_endpoint(metadata.health_endpoint.clone())
            .resilience(worker.resilience().clone())
            // The resolved thresholds stand as the defaults the spec's block re-resolves against,
            // so a rebuild without the gateway config keeps the effective thresholds.
            .overload(metadata.spec.overload)
            .overload_defaults(metadata.overload)
            .zmq_startup_timeout(metadata.zmq_startup_timeout)
            .status(worker.status());
        builder.discovered_models = metadata.has_discovered_models();
        builder.kv_report_error = metadata.kv_report_error;
        builder.provider_managed_kv = metadata.provider_managed_kv;
        if let Some(previous) = worker.as_any().downcast_ref::<BasicWorker>() {
            builder.key_check = previous.key_check.clone();
            builder = builder.circuit_breaker_config(previous.circuit_breaker_config());
            builder.zmq_rank_discovery = previous.zmq_rank_discovery.clone();
            #[cfg(feature = "workflow")]
            {
                builder.explicit_card_fields = previous.explicit_card_fields;
            }
            builder
                .http_request_base_url
                .clone_from(&previous.http_request_base_url);
            // The policy guard is carried independently so replacing the client via
            // `.http_client(...)` on the carried builder still carries the guard.
            builder.http_client_policy_guard = previous.http_client_policy_guard().cloned();
            if previous.http_client.is_initialized() {
                builder = builder.http_client_slot(Arc::clone(&previous.http_client));
            }
        } else if let Some(client) = worker.http_client_handle_if_initialized() {
            builder = builder.http_client(client);
        }
        if let Some(connector) = worker.engine_connector() {
            builder = builder.engine_connector(connector);
        }
        if let Some(timeout) = metadata.zmq_request_timeout {
            builder = builder.zmq_request_timeout(timeout);
        }
        builder
    }

    /// Set the bootstrap port (for prefill workers in PD disaggregation)
    pub fn bootstrap_port(mut self, port: Option<u16>) -> Self {
        self.spec.bootstrap_port = port;
        self
    }

    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.spec.api_key = Some(api_key.into());
        self
    }

    /// Detection can add a scheme to a bare address. Only the original can authorize the key.
    pub fn discovery_api_key(mut self, original: &str, key: &str) -> Self {
        self.key_check = WorkerKeyCheck::discovered_at(original);
        self.api_key(key)
    }

    /// Set the worker type (Regular, Prefill, or Decode)
    pub fn worker_type(mut self, worker_type: WorkerType) -> Self {
        self.spec.worker_type = worker_type;
        self
    }

    /// Set the connection mode (HTTP, gRPC or ZMQ)
    pub fn connection_mode(mut self, mode: ConnectionMode) -> Self {
        self.spec.connection_mode = mode;
        self
    }

    pub fn runtime_type(mut self, runtime_type: RuntimeType) -> Self {
        self.spec.runtime_type = runtime_type;
        self
    }

    /// Set the explicit ZMQ handshake bind address (replaces the address
    /// derived from the ipc:// worker URL). Only meaningful for ZMQ workers.
    pub fn zmq_handshake_address(mut self, address: impl Into<String>) -> Self {
        self.spec.zmq_handshake_address = Some(address.into());
        self
    }

    /// Set labels for worker identification.
    pub fn labels(mut self, labels: HashMap<String, String>) -> Self {
        // The declared-provider mark stays as this spec has it, whatever the map says.
        let mark = self.spec.labels.remove_entry(DECLARED_PROVIDER_LABEL);
        self.spec.labels = labels;
        self.spec.labels.remove(DECLARED_PROVIDER_LABEL);
        self.spec.labels.extend(mark);
        self
    }

    /// Record the labels discovery read from the engine for this worker (before the operator's
    /// labels were merged over them).
    pub fn discovered_labels(mut self, labels: HashMap<String, String>) -> Self {
        self.discovered_labels = labels;
        self
    }

    /// Add a single label.
    pub fn label(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.spec.labels.insert(key.into(), value.into());
        self
    }

    /// Set the resolved health check configuration.
    pub fn health_config(mut self, config: HealthCheckConfig) -> Self {
        self.health_config = Some(config);
        self
    }

    /// Override the initial lifecycle status.
    pub fn status(mut self, status: WorkerStatus) -> Self {
        self.initial_status = Some(status);
        self
    }

    /// Set health check endpoint path (internal-only, from router config).
    pub fn health_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.health_endpoint = endpoint.into();
        self
    }

    /// Set the longest any one stage of a ZMQ engine's startup handshake may stay silent; it alone
    /// covers the engine's init between its HELLO and its READY.
    pub fn zmq_startup_timeout(mut self, timeout: Duration) -> Self {
        self.zmq_startup_timeout = Some(timeout);
        self
    }

    /// Set the bound on a request over the worker's ZMQ link, from dispatch to last message: a
    /// stream the engine leaves silent ends at it and the engine request is aborted.
    pub fn zmq_request_timeout(mut self, timeout: Duration) -> Self {
        self.zmq_request_timeout = Some(timeout);
        self
    }

    pub fn circuit_breaker_config(mut self, config: CircuitBreakerConfig) -> Self {
        self.circuit_breaker_config = config;
        self
    }

    /// Hand the worker an engine connection that is already made (gRPC or ZMQ), so its first use
    /// needs no connect.
    pub fn engine_connection(mut self, connection: impl EngineConnection) -> Self {
        self.engine_connection = Some(Arc::new(connection));
        self
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn zmq_rank_discovery(mut self, discovery: ZmqRankDiscovery) -> Self {
        self.zmq_rank_discovery = discovery;
        self
    }

    #[cfg(any(feature = "workflow", test))]
    pub(crate) fn shared_engine_connection(mut self, slot: Arc<EngineConnectionCache>) -> Self {
        self.shared_engine_connection = Some(slot);
        self
    }

    /// A gRPC or ZMQ worker with neither this nor a default connector refuses its connect.
    pub fn engine_connector(mut self, connector: Arc<dyn EngineConnector>) -> Self {
        self.engine_connector = Some(connector);
        self
    }

    /// Set the sender on which the worker tells the manager's loop that its connection completed or
    /// its liveness veto moved.
    pub fn connect_signal_tx(mut self, tx: mpsc::UnboundedSender<WorkerSignal>) -> Self {
        self.connect_signal_tx = Some(tx);
        self
    }

    /// The strong handle keeps the client's shared cache entry alive for the worker's lifetime.
    pub fn http_client(mut self, client: Arc<reqwest::Client>) -> Self {
        self.http_client = Some(Arc::new(LazyHttpClient::ready(client)));
        self
    }

    /// Set a worker-directed HTTP client slot directly (for example a cache-backed hot-reloadable
    /// slot from [`crate::connection::http_client::WorkerHttpClientCache::slot`]).
    pub fn http_client_slot(mut self, slot: Arc<LazyHttpClient>) -> Self {
        self.http_client = Some(slot);
        self
    }

    /// Attach a live [`PoolTlsPolicyGuard`] so the worker's HTTP calls fail closed as soon as the
    /// pool's `BackendTLSPolicy` rotates or is removed.
    pub fn http_client_policy_guard(mut self, guard: PoolTlsPolicyGuard) -> Self {
        self.http_client_policy_guard = Some(guard);
        self
    }

    /// Set the base URL the worker's health, admin, metrics and label-refresh HTTP calls go to,
    /// leaving [`Worker::base_url`] unchanged.
    pub fn http_request_base_url(mut self, url: impl Into<String>) -> Self {
        self.http_request_base_url = Some(url.into());
        self
    }

    /// Set whether the worker's HTTP client speaks HTTP/2 with prior knowledge.
    pub fn http2(mut self, http2: bool) -> Self {
        self.http2 = http2;
        self
    }

    /// Set the resolved resilience config.
    pub fn resilience(mut self, resilience: ResolvedResilience) -> Self {
        self.resilience = Some(resilience);
        self
    }

    /// Set per-worker overload threshold overrides (carried on the spec so they survive replacement
    /// and show up in `GET /workers`).
    pub fn overload(mut self, overrides: OverloadUpdate) -> Self {
        self.spec.overload = overrides;
        self
    }

    /// Set the gateway-level overload thresholds the spec overrides resolve against (per signal:
    /// worker override, else this default).
    pub fn overload_defaults(mut self, defaults: OverloadThresholds) -> Self {
        self.overload_defaults = defaults;
        self
    }

    /// Set KV connector type (e.g., "MooncakeConnector", "NixlConnector")
    pub fn kv_connector(mut self, connector: impl Into<String>) -> Self {
        self.spec.kv_connector = Some(connector.into());
        self
    }

    /// Set KV role (e.g., "kv_producer", "kv_consumer", "kv_both")
    pub fn kv_role(mut self, role: impl Into<String>) -> Self {
        self.spec.kv_role = Some(role.into());
        self
    }

    /// Set KV transfer engine id (the engine's `kv_transfer_config.engine_id`)
    pub fn kv_engine_id(mut self, engine_id: impl Into<String>) -> Self {
        self.spec.kv_engine_id = Some(engine_id.into());
        self
    }

    /// A provider owns this row's KV settings and refreshes them as a unit.
    pub fn provider_managed_kv(mut self, managed: bool) -> Self {
        self.provider_managed_kv = managed;
        self
    }

    /// A label edit retains a conflicting report until a new report replaces it.
    pub fn kv_report_error(mut self, error: Option<&'static str>) -> Self {
        self.kv_report_error = error;
        self
    }

    /// Set when the gateway hands this worker's engine a grammar: on every turn, or only when the
    /// request asks ([`ConstrainedDecoding`]).
    pub fn constrained_decoding(mut self, policy: ConstrainedDecoding) -> Self {
        self.spec.constrained_decoding = Some(policy);
        self
    }

    /// Set worker priority (higher value = higher priority)
    pub fn priority(mut self, priority: u32) -> Self {
        self.spec.priority = priority;
        self
    }

    /// Set worker cost factor (baseline = 1.0)
    pub fn cost(mut self, cost: f32) -> Self {
        self.spec.cost = cost;
        self
    }

    /// Set models this worker can serve. A change of model id or shape clears
    /// `explicit_card_fields`, so callers must set `explicit_card_fields` after `.models(...)`.
    /// A change of the cards also clears `discovered_models`.
    pub fn models(mut self, models: impl Into<WorkerModels>) -> Self {
        let models = models.into();
        #[cfg(feature = "workflow")]
        if !matches!(
            (&self.spec.models, &models),
            (WorkerModels::Single(prev), WorkerModels::Single(next)) if prev.id == next.id
        ) {
            self.explicit_card_fields = ExplicitCardFields::empty();
        }
        if self.spec.models.all() != models.all() {
            self.discovered_models = false;
            self.spec.labels.remove(DECLARED_PROVIDER_LABEL);
        }
        self.spec.models = models;
        self
    }

    /// Set a single model this worker can serve. Delegates to [`Self::models`], so a change of
    /// model id or shape clears `explicit_card_fields`; set `explicit_card_fields` after
    /// `.model(...)`.
    pub fn model(self, model: ModelCard) -> Self {
        self.models(WorkerModels::Single(Box::new(model)))
    }

    /// Mark the spec's models as upstream-discovered so refresh skips restoring dated variants.
    pub fn discovered_models(mut self, discovered: bool) -> Self {
        self.discovered_models = discovered;
        self
    }

    /// The models the operator declared, where discovered ones take their place.
    pub fn declared_models(mut self, declared: &WorkerModels) -> Self {
        let p = super::basic::shared_card_provider(declared.all());
        self.declared_provider = Some(p.map_or("", |p| p.as_str()).to_owned());
        self
    }

    /// Make the worker data-parallel rank `rank` of `size`, its URL becoming that rank's URL.
    pub fn dp_config(mut self, rank: usize, size: usize) -> Self {
        let base_url = self.spec.url.clone();
        self.spec.url = rank_url(&base_url, rank);
        self.spec.dp_base_url = Some(base_url);
        self.spec.dp_rank = Some(rank);
        self.spec.dp_size = Some(size);
        self
    }

    /// Configure a grouped ZMQ DP worker: one worker and one socket set that `size` engines dial
    /// into.
    pub fn zmq_engine_group(mut self, size: usize) -> Self {
        self.spec.dp_size = Some(size);
        self
    }

    pub fn build(mut self) -> BasicWorker {
        use std::sync::atomic::AtomicBool;

        use tokio::sync::OnceCell;

        let (key, labels) = (DECLARED_PROVIDER_LABEL, &mut self.spec.labels);
        match (self.declared_provider.take(), self.discovered_models) {
            (Some(mark), true) => _ = labels.insert(key.into(), mark),
            (Some(_), false) => _ = labels.remove(key),
            (None, true) => _ = labels.entry(key.into()).or_default(),
            (None, false) => {}
        }
        let candidate_connector = self.engine_connector.or_else(D::default_connector);
        let supports_tls = candidate_connector
            .as_deref()
            .is_some_and(EngineConnector::supports_tls);
        self.key_check
            .validate_with_tls(&mut self.spec, supports_tls);

        // An ipc:// ZMQ worker has no host, so bootstrap_host is not derived for it; host:port
        // parsing would warn and default to localhost.
        if self.spec.connection_mode != ConnectionMode::Zmq {
            self.spec.bootstrap_host = bootstrap_host(&self.spec);
        }

        let health_config = self
            .health_config
            .unwrap_or_else(|| self.spec.health.apply_to(&HealthCheckConfig::default()));

        let redacted_url = self.spec.redacted_url();
        let mut metadata = WorkerMetadata {
            overload: OverloadThresholds::resolve(&self.spec.overload, self.overload_defaults),
            pd_pairing: PdPairing::derive(&self.spec),
            nixl_push: self
                .kv_report_error
                .map_or_else(|| NixlPushEndpoint::of(&self.spec), Err),
            kv_report_error: self.kv_report_error,
            provider_managed_kv: self.provider_managed_kv,
            running_window: running_window(&self.spec.labels, &redacted_url),
            peer_prefix: PeerPrefix::of(&self.spec),
            media_ref_schemes: MediaRefSchemes::of(&self.spec),
            bootstrap_port: resolved_bootstrap_port(&self.spec, &redacted_url),
            redacted_url,
            decoding: DecodingLabels::of(&self.spec),
            spec: Arc::new(self.spec),
            spec_card_index: SpecCardIndex::default(),
            health_config,
            health_endpoint: self.health_endpoint,
            zmq_startup_timeout: self
                .zmq_startup_timeout
                .unwrap_or(Duration::from_secs(DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS)),
            zmq_request_timeout: self.zmq_request_timeout,
            http2: self.http2,
            discovered_labels: Arc::new(self.discovered_labels),
        };
        metadata.spec_card_index =
            SpecCardIndex::for_spec(&metadata.spec).with_discovered(self.discovered_models);

        let engine_connector = if self.key_check.result().is_ok() {
            candidate_connector
        } else {
            self.engine_connection = None;
            self.shared_engine_connection = None;
            None
        };

        let engine_connection = if let Some(slot) = self.shared_engine_connection {
            slot
        } else {
            let cell = OnceCell::new();
            if let Some(connection) = self.engine_connection {
                cell.set(connection).ok();
            }
            Arc::new(EngineConnectionCache::new(cell))
        };

        let initial_status =
            self.initial_status
                .unwrap_or(if metadata.health_config.disable_health_check {
                    WorkerStatus::Ready
                } else {
                    WorkerStatus::Pending
                });

        let http_client = match (self.http_client, self.http_client_policy_guard) {
            (Some(slot), Some(guard)) => match Arc::try_unwrap(slot) {
                Ok(mut owned) => {
                    owned.set_policy_guard(guard);
                    Arc::new(owned)
                }
                Err(shared) => Arc::new(shared.with_policy_guard(guard)),
            },
            (Some(slot), None) => slot,
            (None, Some(guard)) => Arc::new(LazyHttpClient::deferred_with_policy_guard(guard)),
            (None, None) => Arc::new(LazyHttpClient::deferred()),
        };

        let resilience = self.resilience.unwrap_or_default();

        let metric_handles = Arc::new(WorkerHandles::new(metadata.spec.url.as_str()));
        let card_index = Arc::new(CardIndex::from_spec(metadata.spec.models.all()));

        let runtime = Arc::new(WorkerRuntime::new(&metadata.spec.url, initial_status));
        let engine_activity = ArcSwap::from(runtime.engine_activity());
        let load_key = runtime.load_key().clone();
        let native_realtime_capabilities = if metadata.spec.connection_mode == ConnectionMode::Grpc
        {
            metadata
                .spec
                .labels
                .get(crate::realtime::REALTIME_NATIVE_CAPABILITIES_LABEL)
                .and_then(|raw| {
                    match crate::realtime::NativeRealtimeCapabilities::decode_label(raw) {
                        Ok(caps) => Some(Arc::new(caps)),
                        Err(error) => {
                            tracing::warn!(
                                url = %metadata.redacted_url,
                                %error,
                                "Ignoring invalid native realtime capabilities label"
                            );
                            None
                        }
                    }
                })
        } else {
            None
        };

        BasicWorker {
            grpc_dial: Default::default(),
            key_check: self.key_check,
            zmq_rank_discovery: self.zmq_rank_discovery,
            kv_engine_id: Arc::new(ArcSwapOption::new(
                metadata.spec.kv_engine_id.clone().map(Arc::new),
            )),
            kv_engine_id_unconfirmed: Arc::new(AtomicBool::new(false)),
            runtime: ArcSwap::from(runtime),
            engine_activity,
            circuit_breaker: ArcSwap::from_pointee(CircuitBreaker::with_config_and_label(
                self.circuit_breaker_config,
                metadata.spec.url.clone(),
            )),
            prepared_input: PreparedInputCapability::of(&metadata.spec.labels).map(Arc::new),
            native_realtime_capabilities,
            metadata,
            engine_connection,
            engine_connector,
            load_source: Arc::new(OnceCell::new()),
            zmq_connect_started: Arc::new(AtomicBool::new(false)),
            zmq_connect_abort: Arc::new(ArcSwapOption::empty()),
            superseded: AtomicBool::new(false),
            liveness_retired: Arc::new(AtomicBool::new(false)),
            reported_window: Default::default(),
            connect_signal_tx: self.connect_signal_tx,
            card_index,
            http_client,
            http_request_base_url: self.http_request_base_url,
            status_tables: StatusTables::of(&resilience),
            resilience,
            completion_sink: Arc::new(std::sync::RwLock::new(None)),
            metric_handles,
            load_key,
            #[cfg(feature = "workflow")]
            explicit_card_fields: self.explicit_card_fields,
        }
    }
}

/// In an address with no base, a trailing `@` and digits are a userinfo and a host, not a rank:
/// `http://token@8080` has host `0.0.31.144`.
fn bootstrap_host(spec: &WorkerSpec) -> String {
    let dialled = spec.dp_base_url.as_deref().unwrap_or(spec.url.as_str());
    let host_of = |address: &str| {
        url::Url::parse(address)
            .ok()
            .and_then(|parsed| parsed.host_str().map(str::to_string))
    };
    // Without a scheme (`worker1:8080`) the URL library takes the host for
    // one and finds no host: such an address is read again behind `http://`.
    let host = host_of(dialled).or_else(|| {
        (!dialled.contains("://"))
            .then(|| host_of(&format!("http://{dialled}")))
            .flatten()
    });
    host.unwrap_or_else(|| {
        // Named with no rank read out of it: the log mask reads digits behind the last `@` as a
        // rank and would write a token before them as the host.
        let shown = Endpoint::parse(dialled).map_or_else(
            |_| "<unparsable address>".to_string(),
            |address| address.redacted(),
        );
        tracing::warn!("Failed to parse URL '{shown}', defaulting to localhost");
        "localhost".to_string()
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{connection::client_factory::http_client, identity::basic::Worker};

    type BasicWorkerBuilder = super::BasicWorkerBuilder;

    #[test]
    fn a_rebuild_checks_the_new_key_against_the_original_address() {
        use crate::test_support::NoEngine;

        let grpc = "grpc://worker:50051";
        let bare = "worker:50051";
        for (original, first, next, allowed) in [
            (Some(grpc), "bad ", "valid", true),
            (None, "bad ", "valid", true),
            (None, "bad ", "", true),
            (None, "valid", "bad ", false),
            (Some(bare), "bad ", "valid", false),
            (Some(bare), "first", "valid", false),
            (Some(bare), "", "valid", false),
            (Some(bare), "first", "", true),
        ] {
            let builder = BasicWorkerBuilder::new(grpc).connection_mode(ConnectionMode::Grpc);
            let initial = match original {
                Some(address) => builder.discovery_api_key(address, first),
                None => builder.api_key(first),
            };
            let worker: Arc<dyn Worker> = Arc::new(initial.build());
            assert_eq!(
                BasicWorkerBuilder::check_replacement_key(worker.as_ref(), next).is_ok(),
                allowed,
                "{original:?}, {first:?} -> {next:?}"
            );
            let corrected: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::carrying(&worker)
                    .api_key(next)
                    .engine_connection(NoEngine)
                    .build(),
            );
            let carried = BasicWorkerBuilder::carrying(&corrected)
                .engine_connection(NoEngine)
                .build();
            for held in [corrected.as_ref(), &carried] {
                assert_eq!(
                    held.engine_connection_if_initialized().is_some(),
                    allowed,
                    "{original:?}, {first:?} -> {next:?}"
                );
                if allowed && !next.is_empty() {
                    assert_eq!(held.api_key().map(String::as_str), Some(next));
                } else if original.is_some() || next.is_empty() {
                    assert!(held.api_key().is_none());
                }
            }
        }
    }

    #[test]
    fn discovery_checks_the_original_scheme_in_either_builder_order() {
        use crate::{test_support::NoEngine, worker::EngineDial};

        let grpc = "grpc://worker:50051";
        for (original, key, allowed) in [
            (grpc, "key", true),
            ("worker:50051", "key", false),
            (grpc, "bad ", false),
            ("worker:50051", "", true),
        ] {
            let builder = || BasicWorkerBuilder::new(grpc).engine_connection(NoEngine);
            for worker in [
                builder()
                    .discovery_api_key(original, key)
                    .connection_mode(ConnectionMode::Grpc),
                builder()
                    .connection_mode(ConnectionMode::Grpc)
                    .discovery_api_key(original, key),
            ] {
                let worker: Arc<dyn Worker> = Arc::new(worker.build());
                let rebuilt = BasicWorkerBuilder::carrying(&worker)
                    .engine_connection(NoEngine)
                    .build();
                for held in [worker.as_ref(), &rebuilt] {
                    assert_eq!(EngineDial::for_worker(held).is_ok(), allowed, "{original}");
                    assert_eq!(
                        held.api_key().is_some(),
                        allowed && !key.is_empty(),
                        "{original}"
                    );
                    assert_eq!(
                        held.engine_connection_if_initialized().is_some(),
                        allowed,
                        "{original}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn a_keyed_grpc_worker_with_an_http_url_cannot_reuse_a_connection() {
        use crate::test_support::{CountingConnector, NoEngine};

        let builder =
            || BasicWorkerBuilder::new("http://worker:50051").connection_mode(ConnectionMode::Grpc);
        let plain = builder().engine_connection(NoEngine).build();
        assert!(plain.engine_connection_if_initialized().is_some());
        let connector = Arc::new(CountingConnector::default());
        let keyed = builder()
            .api_key("worker-key")
            .engine_connection(NoEngine)
            .engine_connector(connector.clone())
            .build();
        assert!(keyed.engine_connection_if_initialized().is_none());
        assert!(keyed.inherit_shared_state_from(&plain));
        assert!(keyed.engine_connection_if_initialized().is_none());
        let error = keyed.engine_connection().await.err().expect("refused");
        assert!(
            error.to_string().contains("explicit grpc:// URL"),
            "{error}"
        );
        assert_eq!(connector.connects(), 0);
    }

    #[test]
    fn a_builder_from_a_url_is_the_builder_from_its_default_spec() {
        let from_url = BasicWorkerBuilder::new("http://w:1").build();
        let from_spec = BasicWorkerBuilder::from_spec(WorkerSpec::new("http://w:1")).build();
        assert_eq!(
            format!("{:?}", from_url.metadata().spec),
            format!("{:?}", from_spec.metadata().spec)
        );
        assert_eq!(
            format!("{:?}", from_url.metadata().health_config),
            format!("{:?}", from_spec.metadata().health_config)
        );
        assert_eq!(from_url.metadata().health_endpoint, "/health");
        assert_eq!(
            from_url.metadata().health_endpoint,
            from_spec.metadata().health_endpoint
        );
        assert_eq!(from_url.worker_type(), from_spec.worker_type());
        assert_eq!(from_url.is_healthy(), from_spec.is_healthy());
    }

    #[test]
    fn the_rendered_url_masks_a_userinfo_and_keeps_a_plain_url_byte_for_byte() {
        let plain = BasicWorkerBuilder::new("http://Worker:8080/").build();
        assert_eq!(plain.redacted_url(), plain.url());
        let with_secret = BasicWorkerBuilder::new("http://user:secret@worker:8080")
            .dp_config(2, 4)
            .build();
        assert_eq!(with_secret.url(), "http://user:secret@worker:8080@2");
        assert_eq!(with_secret.redacted_url(), "http://***@worker:8080@2");
    }

    #[test]
    fn the_rendered_url_reads_no_rank_out_of_an_address_its_spec_does_not_rank() {
        let alone = BasicWorkerBuilder::new("http://pebble@2130706433").build();
        assert_eq!(alone.redacted_url(), "http://***@2130706433");
        let mut spec = WorkerSpec::new("http://pebble@2130706433");
        spec.dp_base_url = Some("http://other:8000".to_string());
        let beside = BasicWorkerBuilder::from_spec(spec).build();
        assert_eq!(beside.redacted_url(), "http://***@2130706433");
    }

    #[test]
    fn the_rendered_url_keeps_a_socket_path_that_ends_like_a_rank() {
        for url in ["ipc:///tmp/w", "ipc:///tmp/w@0", "ipc:///tmp/w@00"] {
            let alone = BasicWorkerBuilder::new(url).build();
            assert_eq!(alone.redacted_url(), url);
            let mut spec = WorkerSpec::new(url);
            spec.dp_base_url = Some("ipc:///tmp/g".to_string());
            let beside = BasicWorkerBuilder::from_spec(spec).build();
            assert_eq!(beside.redacted_url(), url);
        }
        let mut spec = WorkerSpec::new("ipc:///tmp/g@1");
        spec.dp_base_url = Some("ipc:///tmp/g".to_string());
        let ranked = BasicWorkerBuilder::from_spec(spec).build();
        assert_eq!(ranked.redacted_url(), "ipc:///tmp/g@1");
    }

    #[test]
    fn a_ranks_url_is_formed_in_one_place() {
        let base = "http://worker:8000";
        for (rank, url) in [
            "http://worker:8000@0",
            "http://worker:8000@1",
            "http://worker:8000@2",
        ]
        .into_iter()
        .enumerate()
        {
            let worker = BasicWorkerBuilder::new(base).dp_config(rank, 3).build();
            assert_eq!(rank_url(base, rank), url);
            assert_eq!(worker.url(), url);
        }
    }

    #[test]
    fn zmq_engine_group_sets_size_without_rank_or_url_rewrite() {
        let worker = BasicWorkerBuilder::new("ipc:///tmp/w.ipc")
            .connection_mode(ConnectionMode::Zmq)
            .zmq_engine_group(4)
            .build();
        assert_eq!(worker.metadata().spec.url, "ipc:///tmp/w.ipc");
        assert_eq!(worker.metadata().spec.dp_size, Some(4));
        assert_eq!(worker.metadata().spec.dp_rank, None);
        assert_eq!(worker.metadata().zmq_engine_count(), Some(4));
    }

    #[test]
    fn ungrouped_worker_awaits_the_engines_it_is_dialed_by() {
        let worker = BasicWorkerBuilder::new("ipc:///tmp/w.ipc")
            .connection_mode(ConnectionMode::Zmq)
            .build();
        assert_eq!(worker.metadata().zmq_engine_count(), None);
    }

    #[test]
    fn http_client_is_deferred_until_first_use_and_shared_across_clones() {
        let worker = BasicWorkerBuilder::new("ipc:///tmp/w.ipc")
            .connection_mode(ConnectionMode::Zmq)
            .build();
        assert!(worker.http_client.cell_is_empty());
        let clone = worker.clone();
        let client = worker.http_client();
        assert!(!worker.http_client.cell_is_empty());
        assert!(Arc::ptr_eq(&client, &clone.http_client()));
    }

    #[test]
    fn provided_http_client_is_used_as_is() {
        let worker = BasicWorkerBuilder::new("http://localhost:8080")
            .http_client(Arc::new(http_client()))
            .build();
        assert!(!worker.http_client.cell_is_empty());
    }

    #[test]
    fn carrying_preserves_pool_tls_policy_guard_when_http_client_is_replaced() {
        use crate::{
            connection::{
                backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard},
                http_client::STALE_POOL_TLS_POLICY,
            },
            identity::basic::{is_tls_policy_current, try_http_client},
            inference_pool::InferencePoolKey,
        };

        let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
        let pool = InferencePoolKey::new("ml", "llama").unwrap();
        let policy = Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![b"ca-v1".to_vec()],
            sni_hostname: Some("llama.ml.svc".to_string()),
            ..BackendTlsPolicyConfig::default()
        });
        tls_registry.replace(HashMap::from([(pool.clone(), Arc::clone(&policy))]));
        let guard = PoolTlsPolicyGuard::new(Arc::clone(&tls_registry), pool, policy.digest());

        let original: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://10.0.0.1:8443")
                .http_client(Arc::new(http_client()))
                .http_client_policy_guard(guard)
                .build(),
        );
        let replacement = Arc::new(http_client());
        let rebuilt = BasicWorkerBuilder::carrying(&original)
            .http_client(Arc::clone(&replacement))
            .build();

        assert!(Arc::ptr_eq(&rebuilt.http_client(), &replacement));
        assert!(rebuilt.http_client_policy_guard().is_some());
        assert!(is_tls_policy_current(&rebuilt));
        assert!(try_http_client(&rebuilt).is_ok());

        tls_registry.replace(HashMap::new());
        assert!(!is_tls_policy_current(&rebuilt));
        assert_eq!(
            try_http_client(&rebuilt).unwrap_err(),
            STALE_POOL_TLS_POLICY
        );
    }

    #[test]
    fn overload_overrides_resolve_per_signal_against_gateway_defaults() {
        let worker = BasicWorkerBuilder::new("http://w:1")
            .overload(OverloadUpdate {
                waiting_requests: None,
                token_usage: Some(0.5),
            })
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(16),
                token_usage: Some(0.9),
            })
            .build();
        assert_eq!(
            worker.metadata().overload,
            OverloadThresholds {
                waiting_requests: Some(16),
                token_usage: Some(0.5),
            }
        );
        assert_eq!(worker.metadata().spec.overload.token_usage, Some(0.5));
    }

    #[test]
    fn spec_overload_block_alone_enables_protection() {
        let mut spec = WorkerSpec::new("http://w:1");
        spec.overload.waiting_requests = Some(4);
        let worker = BasicWorkerBuilder::from_spec(spec).build();
        assert!(worker.metadata().overload.is_enabled());
        assert_eq!(worker.metadata().overload.waiting_requests, Some(4));

        let plain = BasicWorkerBuilder::new("http://w:2").build();
        assert!(!plain.metadata().overload.is_enabled());
    }

    #[test]
    fn zmq_handshake_address_reaches_the_built_spec() {
        let worker = BasicWorkerBuilder::new("ipc:///tmp/w.ipc")
            .connection_mode(ConnectionMode::Zmq)
            .zmq_handshake_address("tcp://127.0.0.1:30500")
            .build();
        assert_eq!(
            worker.metadata().spec.zmq_handshake_address.as_deref(),
            Some("tcp://127.0.0.1:30500")
        );
    }

    #[test]
    fn zmq_request_timeout_reaches_the_built_metadata() {
        let bounded = BasicWorkerBuilder::new("ipc:///tmp/w.ipc")
            .connection_mode(ConnectionMode::Zmq)
            .zmq_request_timeout(Duration::from_secs(90))
            .build();
        assert_eq!(
            bounded.metadata().zmq_request_timeout,
            Some(Duration::from_secs(90))
        );
        let unbounded = BasicWorkerBuilder::new("ipc:///tmp/w2.ipc")
            .connection_mode(ConnectionMode::Zmq)
            .build();
        assert_eq!(unbounded.metadata().zmq_request_timeout, None);
    }

    #[test]
    fn test_basic_worker_builder_minimal() {
        let worker = BasicWorkerBuilder::new("http://localhost:8080").build();

        assert_eq!(worker.url(), "http://localhost:8080");
        assert_eq!(worker.worker_type(), &WorkerType::Regular);
        assert_eq!(worker.connection_mode(), &ConnectionMode::Http);
        assert!(!worker.is_healthy());
        assert_eq!(worker.status(), WorkerStatus::Pending);
    }

    #[test]
    fn test_basic_worker_builder_with_type() {
        let worker = BasicWorkerBuilder::new("http://localhost:8080")
            .worker_type(WorkerType::Decode)
            .build();

        assert_eq!(worker.url(), "http://localhost:8080");
        assert_eq!(worker.worker_type(), &WorkerType::Decode);
        assert_eq!(worker.connection_mode(), &ConnectionMode::Http);
        assert!(!worker.is_healthy());
    }

    fn assert_health_config(worker: &BasicWorker, health_config: &HealthCheckConfig) {
        assert_eq!(
            worker.metadata().health_config.timeout_secs,
            health_config.timeout_secs
        );
        assert_eq!(
            worker.metadata().health_config.check_interval_secs,
            health_config.check_interval_secs
        );
        assert_eq!(
            worker.metadata().health_config.failure_threshold,
            health_config.failure_threshold
        );
        assert_eq!(
            worker.metadata().health_config.success_threshold,
            health_config.success_threshold
        );
    }

    #[test]
    fn test_basic_worker_builder_full() {
        let mut labels = HashMap::new();
        labels.insert("env".to_string(), "prod".to_string());
        labels.insert("region".to_string(), "us-east".to_string());

        let health_config = HealthCheckConfig {
            timeout_secs: 30,
            check_interval_secs: 60,
            failure_threshold: 3,
            success_threshold: 2,
            disable_health_check: false,
            drain_settle_secs: 5,
        };

        let cb_config = CircuitBreakerConfig {
            failure_threshold: 10,
            success_threshold: 5,
            timeout_duration: Duration::from_millis(2000),
            window_duration: Duration::from_millis(30000),
        };

        let worker = BasicWorkerBuilder::new("http://localhost:8080")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .labels(labels.clone())
            .health_config(health_config.clone())
            .health_endpoint("/health")
            .circuit_breaker_config(cb_config)
            .build();

        assert_eq!(worker.url(), "http://localhost:8080");
        assert_eq!(worker.worker_type(), &WorkerType::Prefill);
        assert_eq!(worker.connection_mode(), &ConnectionMode::Grpc);
        assert_eq!(worker.metadata().spec.labels, labels);
        assert_eq!(worker.metadata().health_endpoint, "/health");
        assert_health_config(&worker, &health_config);
    }

    #[test]
    fn test_basic_worker_builder_with_single_label() {
        let worker = BasicWorkerBuilder::new("http://localhost:8080")
            .worker_type(WorkerType::Decode)
            .label("env", "staging")
            .label("version", "v1.2.3")
            .build();

        assert_eq!(
            worker.metadata().spec.labels.get("env"),
            Some(&"staging".to_string())
        );
        assert_eq!(
            worker.metadata().spec.labels.get("version"),
            Some(&"v1.2.3".to_string())
        );
    }

    #[test]
    fn test_dp_aware_worker_builder_minimal() {
        let worker = BasicWorkerBuilder::new("http://localhost:8080")
            .dp_config(2, 8)
            .build();

        assert_eq!(worker.url(), "http://localhost:8080@2");
        assert_eq!(worker.dp_rank(), Some(2));
        assert_eq!(worker.dp_size(), Some(8));
        assert_eq!(worker.worker_type(), &WorkerType::Regular);
    }

    #[test]
    fn test_dp_aware_worker_builder_full() {
        let mut labels = HashMap::new();
        labels.insert("cluster".to_string(), "main".to_string());

        let health_config = HealthCheckConfig {
            timeout_secs: 20,
            check_interval_secs: 45,
            failure_threshold: 5,
            success_threshold: 3,
            disable_health_check: false,
            drain_settle_secs: 5,
        };

        let worker = BasicWorkerBuilder::new("http://localhost:8080")
            .dp_config(3, 16)
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(9090))
            .connection_mode(ConnectionMode::Http)
            .labels(labels.clone())
            .health_config(health_config.clone())
            .health_endpoint("/status")
            .api_key("test_api_key")
            .build();

        assert_eq!(worker.url(), "http://localhost:8080@3");
        assert_eq!(worker.dp_rank(), Some(3));
        assert_eq!(worker.dp_size(), Some(16));
        assert_eq!(worker.metadata().spec.labels, labels);
        assert_eq!(worker.metadata().health_endpoint, "/status");
        assert_health_config(&worker, &health_config);
    }

    #[test]
    fn test_dp_aware_worker_with_grpc() {
        let worker = BasicWorkerBuilder::new("grpc://cluster.local")
            .dp_config(1, 4)
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .label("transport", "grpc")
            .build();

        assert_eq!(worker.url(), "grpc://cluster.local@1");
        assert_eq!(worker.dp_rank(), Some(1));
        assert_eq!(worker.dp_size(), Some(4));
        assert_eq!(worker.worker_type(), &WorkerType::Decode);
        assert_eq!(worker.connection_mode(), &ConnectionMode::Grpc);
        assert_eq!(
            worker.metadata().spec.labels.get("transport"),
            Some(&"grpc".to_string())
        );
    }

    fn bootstrap_host_of(url: &str) -> String {
        let worker = BasicWorkerBuilder::new(url).build();
        worker.metadata().spec.bootstrap_host.clone()
    }

    #[test]
    fn test_parse_bootstrap_host_normal_url() {
        assert_eq!(bootstrap_host_of("http://worker1:8080"), "worker1");
        assert_eq!(bootstrap_host_of("https://10.0.0.5:443"), "10.0.0.5");
        assert_eq!(bootstrap_host_of("grpc://cluster.local"), "cluster.local");
    }

    #[test]
    fn test_parse_bootstrap_host_dp_aware_url() {
        let rank_of = |base: &str, rank: usize| {
            let worker = BasicWorkerBuilder::new(base).dp_config(rank, 8).build();
            worker.metadata().spec.bootstrap_host.clone()
        };
        assert_eq!(rank_of("http://worker1:8080", 0), "worker1");
        assert_eq!(rank_of("http://worker1:8080", 3), "worker1");
        assert_eq!(rank_of("grpc://prefill.local", 7), "prefill.local");
    }

    #[test]
    fn test_parse_bootstrap_host_bare_host() {
        assert_eq!(bootstrap_host_of("worker1:8080"), "worker1");
        assert_eq!(bootstrap_host_of("localhost"), "localhost");
    }

    #[test]
    fn the_bootstrap_host_of_a_worker_with_no_rank_is_the_host_a_client_dials() {
        for (url, host) in [
            ("http://s3cret-token@2130706433", "127.0.0.1"),
            ("https://s3cret-token@2130706433", "127.0.0.1"),
            ("grpc://s3cret-token@2130706433", "2130706433"),
            ("http://adm1n:s3cret@2130706433", "127.0.0.1"),
            ("s3cret-token@2130706433", "127.0.0.1"),
            ("http://s3cret-token@2130706433/", "127.0.0.1"),
            ("http://adm1n:s3cret@2130706433/", "127.0.0.1"),
        ] {
            assert_eq!(bootstrap_host_of(url), host, "{url}");
        }
    }

    #[test]
    #[tracing_test::traced_test]
    fn the_bootstrap_host_of_an_address_no_client_reads_is_localhost() {
        for url in [
            "http://s3cret-token@99999999999",
            "s3cret-token@99999999999",
            "http://s3cret-token@18446744073709551616",
        ] {
            assert_eq!(bootstrap_host_of(url), "localhost", "{url}");
        }
        assert!(!logs_contain("s3cret-token"));
        assert!(logs_contain(
            "Failed to parse URL '<unparsable address>', defaulting to localhost"
        ));
        assert!(logs_contain(
            "Failed to parse URL 'http://***@18446744073709551616', defaulting to localhost"
        ));

        assert_eq!(bootstrap_host_of("ipc:///tmp/engine.sock"), "localhost");
        assert!(logs_contain(
            "Failed to parse URL 'ipc:///tmp/engine.sock', defaulting to localhost"
        ));
    }

    #[test]
    fn the_bootstrap_host_is_the_host_of_the_address_requests_dial() {
        let base = "http://prefill1:8080";
        let ranked = "http://prefill1:8080@3";
        for (url, holds_base, holds_rank, host) in [
            (base, false, false, "prefill1"),
            (ranked, true, true, "prefill1"),
            (ranked, true, false, "prefill1"),
            (ranked, false, true, "0.0.0.3"),
            ("http://other:9000@3", true, true, "prefill1"),
        ] {
            let mut spec = WorkerSpec::new(url);
            spec.dp_base_url = holds_base.then(|| base.to_string());
            spec.dp_rank = holds_rank.then_some(3);
            let worker = BasicWorkerBuilder::from_spec(spec).build();

            let dialled = url::Url::parse(worker.base_url()).unwrap();
            let bootstrap_host = worker.metadata().spec.bootstrap_host.as_str();
            let cell = format!("{url}, a base {holds_base}, a rank {holds_rank}");
            assert_eq!(Some(bootstrap_host), dialled.host_str(), "{cell}");
            assert_eq!(bootstrap_host, host, "{cell}");
        }
    }

    #[test]
    fn test_dp_aware_worker_bootstrap_host() {
        let worker = BasicWorkerBuilder::new("http://prefill1:8080")
            .dp_config(3, 8)
            .worker_type(WorkerType::Prefill)
            .build();

        assert_eq!(worker.metadata().spec.bootstrap_host, "prefill1");
    }

    #[test]
    fn a_trailing_slash_on_the_registered_url_is_not_in_the_join_base() {
        let worker = BasicWorkerBuilder::new("http://h:8000/").build();
        assert_eq!(worker.url(), "http://h:8000/");
        assert_eq!(worker.base_url(), "http://h:8000");
        assert_eq!(
            worker.endpoint_url("/get_server_info"),
            "http://h:8000/get_server_info"
        );
        assert_eq!(
            format!("{}/{}", worker.base_url(), "get_server_info"),
            "http://h:8000/get_server_info"
        );

        let rank = BasicWorkerBuilder::new("http://h:8000/")
            .dp_config(3, 8)
            .build();
        assert_eq!(rank.base_url(), "http://h:8000");
        assert_eq!(
            rank.endpoint_url("/get_server_info"),
            "http://h:8000/get_server_info"
        );
    }

    /// The ZMQ adapter hashes the exact socket path for its handshake port and socket files, so a
    /// trailing slash stays in `base_url()`.
    #[test]
    fn a_trailing_slash_on_a_socket_address_stays_in_the_base() {
        let ipc = BasicWorkerBuilder::new("ipc:///tmp/engine/")
            .connection_mode(ConnectionMode::Zmq)
            .build();
        assert_eq!(ipc.url(), "ipc:///tmp/engine/");
        assert_eq!(ipc.base_url(), "ipc:///tmp/engine/");

        let rank = BasicWorkerBuilder::new("ipc:///tmp/engine/")
            .connection_mode(ConnectionMode::Zmq)
            .dp_config(3, 8)
            .build();
        assert_eq!(rank.base_url(), "ipc:///tmp/engine/");

        let tcp = BasicWorkerBuilder::new("tcp://127.0.0.1:5555/")
            .connection_mode(ConnectionMode::Zmq)
            .build();
        assert_eq!(tcp.base_url(), "tcp://127.0.0.1:5555/");
    }

    #[test]
    fn carrying_keeps_the_declared_cards_provider_until_the_cards_change() {
        use crate::worker::ProviderType;

        let card = |id: &str, provider| ModelCard::new(id).with_provider(provider);
        let declared = WorkerModels::from(vec![card("claude-x", ProviderType::Anthropic)]);
        let found = vec![ModelCard::new("claude-x"), ModelCard::new("local")];
        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://proxy:8000")
                .runtime_type(RuntimeType::External)
                .models(found.clone())
                .discovered_models(true)
                .declared_models(&declared)
                .build(),
        );
        let carried = |models: Vec<ModelCard>| {
            let again = BasicWorkerBuilder::carrying(&proxy).models(models).build();
            again.registered_provider().cloned()
        };
        assert_eq!(carried(found), Some(ProviderType::Anthropic));
        assert_eq!(
            carried(vec![card("grok-3", ProviderType::XAI)]),
            Some(ProviderType::XAI)
        );
        assert_eq!(carried(vec![ModelCard::new("local")]), None);

        let relabeled = |labels: &[(&str, &str)]| {
            let labels = labels.iter().map(|(k, v)| (k.to_string(), v.to_string()));
            let again = BasicWorkerBuilder::carrying(&proxy)
                .labels(labels.collect())
                .build();
            again.registered_provider().cloned()
        };
        let anthropic = Some(ProviderType::Anthropic);
        assert_eq!(relabeled(&[("env", "prod")]), anthropic);
        assert_eq!(relabeled(&[(DECLARED_PROVIDER_LABEL, "openai")]), anthropic);
    }

    #[test]
    fn carrying_models_preserves_discovered_models_only_when_cards_unchanged() {
        let cards = vec![
            ModelCard::new("gpt-4o").with_alias("gpt-4o-2024-08-06"),
            ModelCard::new("gpt-4o-mini"),
        ];
        let discovered: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://external-discovered:8000")
                .runtime_type(RuntimeType::External)
                .models(cards.clone())
                .discovered_models(true)
                .build(),
        );
        assert!(discovered.metadata().has_discovered_models());

        let unchanged = BasicWorkerBuilder::carrying(&discovered)
            .priority(20)
            .models(cards)
            .build();
        assert!(
            unchanged.metadata().has_discovered_models(),
            "rebuilding with identical cards must preserve discovered_models"
        );

        let changed = BasicWorkerBuilder::carrying(&discovered)
            .models(vec![ModelCard::new("gpt-4o")])
            .build();
        assert!(
            !changed.metadata().has_discovered_models(),
            "replacing cards must clear discovered_models"
        );
    }
}
