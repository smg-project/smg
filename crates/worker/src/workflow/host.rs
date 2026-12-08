//! What the steps of a worker workflow ask of the process that runs them.

use std::{fmt, sync::Arc};

use wfaas::{WorkflowError, WorkflowResult};

use crate::{
    connection::{
        backend_tls::BackendTlsPolicyConfig, engine::EngineConnector,
        http_client::WorkerHttpClientCache,
    },
    inference_pool::{InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    labels::DISCOVERY_PROVIDER_LABEL,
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

    /// The connector for gRPC probes and the workers a registration builds.
    fn engine_connector(&self) -> Arc<dyn EngineConnector>;

    /// Per-backend TLS/mTLS policy for `spec`, when the host keeps one
    /// process-locally (for example, Gateway API `BackendTLSPolicy` entries
    /// for `InferencePool` workers whose key material must stay out of
    /// [`WorkerSpec`]).
    fn backend_tls_for(&self, _spec: &WorkerSpec) -> Option<Arc<BackendTlsPolicyConfig>> {
        None
    }
}

/// Whether `url` starts with `https://`, matched ASCII case-insensitively.
pub(crate) fn is_https_url(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

/// Build or fetch the worker-directed HTTP client used for registration probes
/// and stored on the registered worker for subsequent health checks, load
/// reads, and admin calls.
///
/// For `https://` workers owned by [`INFERENCE_POOL_DISCOVERY_PROVIDER`], a
/// valid [`INFERENCE_POOL_LABEL`] and a matching [`BackendTlsPolicyConfig`]
/// from [`WorkflowHost::backend_tls_for`] are required; missing or invalid
/// labels and absent policies fail closed and never fall back to the process
/// default client.
///
/// Note on wire SNI: because pool worker URLs are Pod IP literals, `reqwest`
/// does not send a TLS SNI extension on registration/health probes. Peer
/// certificate verification still enforces `policy.sni_hostname` and
/// `policy.subject_alt_names` via `BackendServerCertVerifier`.
pub(crate) fn registration_client<H: WorkflowHost>(
    host: &H,
    spec: &WorkerSpec,
    http2: bool,
) -> Result<Arc<reqwest::Client>, String> {
    let cache = host.worker_client_cache();
    let is_https = is_https_url(&spec.url);
    let is_inference_pool = spec
        .labels
        .get(DISCOVERY_PROVIDER_LABEL)
        .map(String::as_str)
        == Some(INFERENCE_POOL_DISCOVERY_PROVIDER);

    if is_https && is_inference_pool {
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
        let Some(policy) = host.backend_tls_for(spec) else {
            return Err(format!("no BackendTLSPolicy for InferencePool {key}"));
        };
        return cache.get_or_build_with_tls(&spec.http_pool, http2, &policy);
    }

    if is_https {
        if let Some(policy) = host.backend_tls_for(spec) {
            return cache.get_or_build_with_tls(&spec.http_pool, http2, &policy);
        }
    }

    cache.get(&spec.http_pool, http2)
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
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
        settings::{RegistrationSettings, DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS},
        test_support::{CountingConnector, Members, ScriptedConnector, WorkerRegistry},
        worker::{HttpPoolConfig, WorkerSpec},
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
            overload_defaults: Default::default(),
            health: Default::default(),
            health_endpoint: "/health".to_string(),
            zmq_startup_timeout_secs: DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
            request_timeout_secs: 30,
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
            })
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

        fn backend_tls_for(&self, spec: &WorkerSpec) -> Option<Arc<BackendTlsPolicyConfig>> {
            if !super::is_https_url(&spec.url) {
                return None;
            }
            if spec
                .labels
                .get(DISCOVERY_PROVIDER_LABEL)
                .map(String::as_str)
                != Some(INFERENCE_POOL_DISCOVERY_PROVIDER)
            {
                return None;
            }
            let key = spec
                .labels
                .get(INFERENCE_POOL_LABEL)
                .and_then(|raw| InferencePoolKey::parse(raw).ok())?;
            self.pool_backend_tls.get(&key)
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
