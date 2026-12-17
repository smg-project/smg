//! What the steps of a worker workflow ask of the process that runs them.

use std::{
    fmt,
    net::{IpAddr, SocketAddr},
    sync::Arc,
};

use url::{Host, Url};
use wfaas::{WorkflowError, WorkflowResult};

use crate::{
    connection::{
        backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        engine::EngineConnector,
        http_client::{LazyHttpClient, WorkerHttpClientCache},
    },
    inference_pool::{
        is_https_inference_pool_spec, is_inference_pool_spec, InferencePoolKey,
        INFERENCE_POOL_LABEL,
    },
    registry::{Generation, WorkerRegistry},
    settings::RegistrationSettings,
    worker::WorkerSpec,
};

/// The host of the worker workflows: the process that keeps the worker
/// registry. The steps of this crate read their host through this trait
/// alone.
pub trait WorkflowHost: Send + Sync + 'static {
    /// What the host's registry keeps of a membership generation.
    type Generation: Generation;

    /// What the host's own steps keep on a registration between them. No step
    /// of this crate reads or writes it, and it is not saved with the
    /// registration.
    type RegistrationNotes: Clone + fmt::Debug + Default + Send + Sync + 'static;

    /// The registry the workflows register workers in and remove them from.
    fn worker_registry(&self) -> &Arc<WorkerRegistry<Self::Generation>>;

    /// The clients a registration reaches its worker with.
    fn worker_client_cache(&self) -> &WorkerHttpClientCache;

    /// What the host fixes for every registration it runs.
    fn registration_settings(&self) -> &RegistrationSettings;

    /// Whether this host's label-refresh job can publish a connected ZMQ group's ranks.
    fn discovers_zmq_ranks(&self) -> bool {
        false
    }

    /// Whether the key this host gives the workers it starts with or discovers is withheld from
    /// one at a bare address that answers gRPC, which then registers without it. Otherwise that
    /// worker is refused.
    fn withholds_its_key_from_grpc(&self) -> bool {
        false
    }

    /// The connector for gRPC probes and the workers a registration builds.
    fn engine_connector(&self) -> Arc<dyn EngineConnector>;

    /// Per-`InferencePool` backend TLS/mTLS policy kept process-locally by the
    /// host so TLS key material never enters [`WorkerSpec`].
    ///
    /// Scheme (`https://`), discovery-provider, and pool-label gating are
    /// enforced centrally by `registration_client`; hosts only look up `key`.
    fn pool_backend_tls(&self, key: &InferencePoolKey) -> Option<Arc<BackendTlsPolicyConfig>> {
        self.pool_backend_tls_registry()
            .and_then(|registry| registry.get(key))
    }

    /// Process-local [`PoolBackendTlsRegistry`] backing `InferencePool`
    /// backend TLS policies, when present on the host.
    ///
    /// Used to attach a live [`PoolTlsPolicyGuard`] to registered `https://`
    /// pool workers so policy rotation or removal immediately invalidates
    /// stale worker clients.
    fn pool_backend_tls_registry(&self) -> Option<Arc<PoolBackendTlsRegistry>> {
        None
    }
}

/// Resolved HTTP client, hot-reloadable slot, optional SNI-origin dial base
/// URL, and optional live `InferencePool` TLS policy guard for a worker
/// registration and its subsequent health/admin/metrics requests.
#[derive(Debug)]
pub(crate) struct RegistrationHttpTarget {
    pub(crate) client: Arc<reqwest::Client>,
    pub(crate) slot: Arc<LazyHttpClient>,
    pub(crate) request_base_url: Option<String>,
    pub(crate) policy_guard: Option<PoolTlsPolicyGuard>,
}

/// Whether `url` starts with `https://`, matched ASCII case-insensitively.
pub(crate) fn is_https_url(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

/// Error marker included when an `InferencePool` registration is rejected
/// because its `BackendTLSPolicy` changed (or became required/removed) while
/// the registration job was queued or running.
///
/// Registration steps match this marker via [`is_pool_tls_superseded`] so
/// superseded registrations terminate immediately instead of retrying and
/// blocking the URL from fresh discovery reconciliation.
pub(crate) const POOL_TLS_SUPERSEDED: &str = "rotated while registration was queued";

/// Whether `error` indicates a superseded `InferencePool` TLS/transport guard
/// that must not be retried by registration steps.
pub(crate) fn is_pool_tls_superseded(error: &WorkflowError) -> bool {
    matches!(
        error,
        WorkflowError::StepFailed { message, .. } if message.contains(POOL_TLS_SUPERSEDED)
    )
}

/// Validate that a discovery-owned plaintext (`http://` or `grpc://`)
/// `InferencePool` worker is explicitly allowed to use plaintext transport in
/// the host's [`PoolBackendTlsRegistry`], returning a live plaintext
/// [`PoolTlsPolicyGuard`] when a registry is attached.
///
/// Returns `Ok(None)` for non-`InferencePool` specs. Fails closed with
/// [`POOL_TLS_SUPERSEDED`] when the pool requires TLS, is invalid/blocked, or
/// is absent from the registry (e.g. its last route was removed).
pub(crate) fn check_plaintext_inference_pool<H: WorkflowHost>(
    host: &H,
    spec: &WorkerSpec,
) -> Result<Option<PoolTlsPolicyGuard>, String> {
    if !is_inference_pool_spec(spec) || is_https_inference_pool_spec(spec) {
        return Ok(None);
    }
    let key = spec
        .labels
        .get(INFERENCE_POOL_LABEL)
        .ok_or_else(|| format!("missing {INFERENCE_POOL_LABEL} label for InferencePool worker"))
        .and_then(|raw| {
            InferencePoolKey::parse(raw).map_err(|err| {
                format!(
                    "invalid {INFERENCE_POOL_LABEL} label {raw:?} for InferencePool worker: {err}"
                )
            })
        })?;
    let registry = host.pool_backend_tls_registry();
    let tls_required_or_not_plaintext =
        registry.as_ref().is_some_and(|reg| !reg.is_plaintext(&key))
            || host.pool_backend_tls(&key).is_some();
    if tls_required_or_not_plaintext {
        return Err(format!(
            "InferencePool {key} is not explicitly plaintext in the current transport \
             snapshot (TLS required, policy invalid or unsupported, or pool no longer \
             routed); refusing plaintext registration ({POOL_TLS_SUPERSEDED})"
        ));
    }
    Ok(registry.map(|reg| PoolTlsPolicyGuard::plaintext(reg, key)))
}

/// Build or fetch the worker-directed HTTP client (and optional SNI-origin
/// request base URL) used for registration probes and stored on the registered
/// worker for subsequent health checks, load reads, label refresh, and admin
/// calls.
///
/// For `https://` workers owned by [`INFERENCE_POOL_DISCOVERY_PROVIDER`], a
/// valid [`INFERENCE_POOL_LABEL`] and a matching [`BackendTlsPolicyConfig`]
/// from [`WorkflowHost::pool_backend_tls`] are required; missing or invalid
/// labels, absent policies, and DNS host/SNI mismatches fail closed and never
/// fall back to the process default client.
///
/// When a pool worker URL is an IPv4 or IPv6 literal and
/// `policy.sni_hostname` is set, the client is pinned to the Pod's
/// `SocketAddr` via [`WorkerHttpClientCache::get_or_build_with_tls_for_addrs`]
/// and `request_base_url` carries `https://<sni>:<port><base_path>` so wire
/// TLS SNI is sent on registration probes and post-registration HTTP calls
/// while [`crate::identity::basic::Worker::base_url`] keeps the canonical Pod
/// IP identity.
pub(crate) fn registration_client<H: WorkflowHost>(
    host: &H,
    spec: &WorkerSpec,
    http2: bool,
    expected_pool_tls_digest: Option<[u8; 32]>,
) -> Result<RegistrationHttpTarget, String> {
    let cache = host.worker_client_cache();

    if is_https_inference_pool_spec(spec) {
        let key = spec
            .labels
            .get(INFERENCE_POOL_LABEL)
            .ok_or_else(|| {
                format!("missing {INFERENCE_POOL_LABEL} label for https InferencePool worker")
            })
            .and_then(|raw| {
                InferencePoolKey::parse(raw).map_err(|err| {
                    format!(
                        "invalid {INFERENCE_POOL_LABEL} label {raw:?} for https InferencePool worker: {err}"
                    )
                })
            })?;
        let registry = host.pool_backend_tls_registry();
        let resolved = registry
            .as_ref()
            .and_then(|reg| reg.get_with_digest(&key))
            .or_else(|| {
                host.pool_backend_tls(&key).map(|policy| {
                    let digest = policy.digest();
                    (policy, digest)
                })
            });
        let Some((policy, actual_digest)) = resolved else {
            return Err(if expected_pool_tls_digest.is_some() {
                format!("no BackendTLSPolicy for InferencePool {key} ({POOL_TLS_SUPERSEDED})")
            } else {
                format!("no BackendTLSPolicy for InferencePool {key}")
            });
        };
        if let Some(expected) = expected_pool_tls_digest {
            if actual_digest != expected {
                return Err(format!(
                    "BackendTLSPolicy for InferencePool {key} {POOL_TLS_SUPERSEDED}; \
                     deferring registration for discovery retry"
                ));
            }
        }
        let policy_guard =
            registry.map(|reg| PoolTlsPolicyGuard::new(reg, key.clone(), actual_digest));
        let parsed = Url::parse(&spec.url)
            .map_err(|err| format!("invalid https InferencePool worker URL: {err}"))?;
        let port = parsed
            .port_or_known_default()
            .ok_or_else(|| "missing port on https InferencePool worker URL".to_owned())?;
        let mut target = match parsed.host() {
            Some(Host::Ipv4(ip)) => {
                build_ip_tls_target(cache, spec, http2, &policy, IpAddr::V4(ip), port, &parsed)
            }
            Some(Host::Ipv6(ip)) => {
                build_ip_tls_target(cache, spec, http2, &policy, IpAddr::V6(ip), port, &parsed)
            }
            Some(Host::Domain(domain)) => {
                if let Some(sni) = policy.sni_hostname.as_deref() {
                    if !domain.eq_ignore_ascii_case(sni) {
                        return Err(format!(
                            "BackendTLSPolicy SNI hostname {sni:?} does not match worker host {domain:?}"
                        ));
                    }
                }
                let client = cache.get_or_build_with_tls(&spec.http_pool, http2, &policy)?;
                let slot = Arc::new(LazyHttpClient::ready(Arc::clone(&client)));
                Ok(RegistrationHttpTarget {
                    client,
                    slot,
                    request_base_url: None,
                    policy_guard: None,
                })
            }
            None => Err("missing host on https InferencePool worker URL".to_owned()),
        }?;
        target.policy_guard = policy_guard;
        return Ok(target);
    }

    if is_inference_pool_spec(spec) {
        let policy_guard = check_plaintext_inference_pool(host, spec)?;
        let slot = Arc::new(cache.slot(&spec.http_pool, http2)?);
        let client = slot.client();
        return Ok(RegistrationHttpTarget {
            client,
            slot,
            request_base_url: None,
            policy_guard,
        });
    }

    let slot = Arc::new(cache.slot(&spec.http_pool, http2)?);
    let client = slot.client();
    Ok(RegistrationHttpTarget {
        client,
        slot,
        request_base_url: None,
        policy_guard: None,
    })
}

fn build_ip_tls_target(
    cache: &WorkerHttpClientCache,
    spec: &WorkerSpec,
    http2: bool,
    policy: &BackendTlsPolicyConfig,
    ip: IpAddr,
    port: u16,
    parsed: &Url,
) -> Result<RegistrationHttpTarget, String> {
    if let Some(origin) = policy.sni_origin(port) {
        let addr = SocketAddr::new(ip, port);
        let client =
            cache.get_or_build_with_tls_for_addrs(&spec.http_pool, http2, policy, &[addr])?;
        let slot = Arc::new(LazyHttpClient::ready(Arc::clone(&client)));
        let base_path = parsed.path().trim_end_matches('/');
        let request_base_url = Some(format!("{origin}{base_path}"));
        Ok(RegistrationHttpTarget {
            client,
            slot,
            request_base_url,
            policy_guard: None,
        })
    } else {
        let client = cache.get_or_build_with_tls(&spec.http_pool, http2, policy)?;
        let slot = Arc::new(LazyHttpClient::ready(Arc::clone(&client)));
        Ok(RegistrationHttpTarget {
            client,
            slot,
            request_base_url: None,
            policy_guard: None,
        })
    }
}

/// The host a workflow's data was given, or the workflow's error for a run
/// that was started without one.
pub fn require_host<H>(host: Option<&Arc<H>>) -> WorkflowResult<&Arc<H>> {
    host.ok_or_else(|| WorkflowError::ContextValueNotFound("host".to_string()))
}

/// The hosts of the steps' own cases.
#[cfg(test)]
pub(crate) mod testing {
    use std::{
        net::Ipv4Addr,
        sync::{Arc, LazyLock, OnceLock},
    };

    use tokio::net::TcpListener;

    use super::WorkflowHost;
    use crate::{
        connection::{
            backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry},
            engine::EngineConnector,
            http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
        },
        inference_pool::InferencePoolKey,
        settings::{RegistrationSettings, DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS},
        test_support::{CountingConnector, Members, ScriptedConnector, WorkerRegistry},
        worker::HttpPoolConfig,
    };

    /// Settings shared by the test hosts.
    pub(crate) fn registration_settings() -> RegistrationSettings {
        RegistrationSettings {
            dp_awareness: Default::default(),
            upstream_http2: false,
            health_check_timeout_secs: 5,
            startup_timeout_secs: 1,
            startup_delay_secs: 0,
            startup_check_interval_secs: 1,
            model_path: None,
            model_aliases: Default::default(),
            retry: Default::default(),
            retries_enabled: true,
            circuit_breaker: Default::default(),
            circuit_breaker_enabled: true,
            overload_defaults: Some(Default::default()),
            health: Default::default(),
            health_endpoint: "/health".to_string(),
            zmq_startup_timeout_secs: DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
            request_timeout_secs: 30,
            tls_only: false,
        }
    }

    /// A host that keeps a registry and nothing else.
    #[derive(Debug)]
    pub(crate) struct RegistryHost {
        pub(crate) worker_registry: Arc<WorkerRegistry>,
    }

    impl WorkflowHost for RegistryHost {
        type Generation = Members;
        type RegistrationNotes = ();

        fn worker_registry(&self) -> &Arc<WorkerRegistry> {
            &self.worker_registry
        }

        fn worker_client_cache(&self) -> &WorkerHttpClientCache {
            // One cache serves every case: this host keeps a registry alone.
            static CACHE: OnceLock<WorkerHttpClientCache> = OnceLock::new();
            CACHE.get_or_init(|| {
                WorkerHttpClientCache::new(WorkerHttpClientSettings {
                    client_identity: None,
                    ca_certificates: Vec::new(),
                    upstream_http2: false,
                    request_timeout_secs: 30,
                    pool_idle_timeout_secs: 0,
                })
            })
        }

        fn registration_settings(&self) -> &RegistrationSettings {
            static SETTINGS: LazyLock<RegistrationSettings> = LazyLock::new(registration_settings);
            &SETTINGS
        }

        fn engine_connector(&self) -> Arc<dyn EngineConnector> {
            Arc::new(CountingConnector::default())
        }
    }

    /// A host for a registration's cases: its own worker clients and
    /// settings (`upstream_http2` decides both), and the connector a case
    /// scripts.
    pub(crate) struct ProbingHost {
        worker_registry: Arc<WorkerRegistry>,
        clients: WorkerHttpClientCache,
        settings: RegistrationSettings,
        connector: Arc<ScriptedConnector>,
        pool_backend_tls: Arc<PoolBackendTlsRegistry>,
        withholds_its_key_from_grpc: bool,
    }

    impl ProbingHost {
        pub(crate) fn new(upstream_http2: bool, connector: ScriptedConnector) -> Arc<Self> {
            Self::with_settings(
                RegistrationSettings {
                    upstream_http2,
                    ..registration_settings()
                },
                connector,
            )
        }

        pub(crate) fn with_settings(
            settings: RegistrationSettings,
            connector: ScriptedConnector,
        ) -> Arc<Self> {
            Arc::new(Self {
                worker_registry: Arc::new(WorkerRegistry::new()),
                clients: WorkerHttpClientCache::new(WorkerHttpClientSettings {
                    client_identity: None,
                    ca_certificates: Vec::new(),
                    upstream_http2: settings.upstream_http2,
                    request_timeout_secs: settings.request_timeout_secs,
                    pool_idle_timeout_secs: 0,
                }),
                settings,
                connector: Arc::new(connector),
                pool_backend_tls: Arc::new(PoolBackendTlsRegistry::new()),
                withholds_its_key_from_grpc: false,
            })
        }

        /// A host, as the gateway is, that withholds its own key from a gRPC worker.
        pub(crate) fn withholding_its_key(connector: ScriptedConnector) -> Arc<Self> {
            let mut host = Arc::into_inner(Self::new(false, connector)).expect("a new host");
            host.withholds_its_key_from_grpc = true;
            Arc::new(host)
        }

        pub(crate) fn pool_backend_tls(&self) -> &Arc<PoolBackendTlsRegistry> {
            &self.pool_backend_tls
        }

        /// How many connects the host's connector was asked for.
        pub(crate) fn connects(&self) -> usize {
            self.connector.connects()
        }
    }

    impl WorkflowHost for ProbingHost {
        type Generation = Members;
        type RegistrationNotes = ();

        fn worker_registry(&self) -> &Arc<WorkerRegistry> {
            &self.worker_registry
        }

        fn worker_client_cache(&self) -> &WorkerHttpClientCache {
            &self.clients
        }

        fn registration_settings(&self) -> &RegistrationSettings {
            &self.settings
        }

        fn engine_connector(&self) -> Arc<dyn EngineConnector> {
            let connector: Arc<ScriptedConnector> = Arc::clone(&self.connector);
            connector
        }

        fn withholds_its_key_from_grpc(&self) -> bool {
            self.withholds_its_key_from_grpc
        }

        fn pool_backend_tls(&self, key: &InferencePoolKey) -> Option<Arc<BackendTlsPolicyConfig>> {
            self.pool_backend_tls.get(key)
        }

        fn pool_backend_tls_registry(&self) -> Option<Arc<PoolBackendTlsRegistry>> {
            Some(Arc::clone(&self.pool_backend_tls))
        }
    }

    /// A worker-directed client of the crate's own cache, as a step hands one
    /// to a probe.
    pub(crate) fn worker_client() -> Arc<reqwest::Client> {
        ProbingHost::new(false, ScriptedConnector::default())
            .worker_client_cache()
            .get(&HttpPoolConfig::default(), false)
            .unwrap()
    }

    /// An engine's HTTP metadata endpoints as a test serves them: each route
    /// answers every GET with its status and JSON body, any other path a 404.
    /// Returns the base URL; the stub serves for as long as the runtime that
    /// spawned it runs.
    pub(crate) async fn serve_json_routes(
        routes: Vec<(&'static str, http::StatusCode, serde_json::Value)>,
    ) -> String {
        let mut router = axum::Router::new();
        for (path, status, body) in routes {
            router = router.route(
                path,
                axum::routing::get(move || {
                    let body = body.clone();
                    async move { (status, axum::Json(body)) }
                }),
            );
        }
        serve_router(router).await
    }

    /// `router` served on a loopback port of the system's choice, any path
    /// it does not route a 404. Returns the base URL; the stub serves for as
    /// long as the runtime that spawned it runs.
    pub(crate) async fn serve_router(router: axum::Router) -> String {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("a loopback port of the system's choice");
        let addr = listener.local_addr().expect("the bound address");
        #[expect(
            clippy::disallowed_methods,
            reason = "a test fixture: the stub lives as long as the test's runtime"
        )]
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        format!("http://{addr}")
    }
}
